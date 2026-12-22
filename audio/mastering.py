import librosa
import numpy as np
import soundfile as sf
import torch
from torch import nn, optim

from models.equalizer import DifferentiableEQ
from models.limiter import DifferentiableLimiter
from training.losses import DSPMatchingLoss
from .loudness import loudest_lufs, loudest_window
from .preprocessing import to_stereo

_GR_HARD_CAP_DB = 3.5    # 최종 리미터 게인 리덕션 절대 상한


_MIN_MAKEUP_DB  = -12.0  # 메이크업 하한(감쇠 허용). GR 상한을 지키기 위해 필요

# 통합 마스터링 루프의 드라이브 게인 Adam 설정.
_DRIVE_STEPS = 300
_DRIVE_LR    = 0.1
# 소프트 페널티가 수렴하지 못한 경우를 위한 결정론적 하드 캡 가드.
_DRIVE_GUARD_STEPS = 80
_DRIVE_GUARD_DB    = 0.25


def master_track(mix_path, ref_path, out_path, sr=44100, num_bands=15,
                 match_amount=1.0, gain_scale_db=8.0, ceiling_db=-0.3, eq_iters=300,
                 max_gr_db=3.0, eq_l2=0.5, eq_smooth=0.5, lr_eq=0.05,
                 limiter_ratio=50.0, limiter_attack_ms=0.1, limiter_release_ms=80.0,
                 limiter_knee_db=1.0):
    """
    최종 풀믹스 마스터링: 전체 곡 톤 매칭과 10초 LUFS/리미터 최적화를 한 루프에서 수행.

    1) 20 Hz ~ 10 kHz DDSP EQ로 풀믹스의 멜 스펙트럼 포락선을 레퍼런스 곡에 매칭(hard_clamp=False, L2/스무딩 페널티 0.5, 코덱 절벽 방지).
    2) 통합 역전파에서 톤 손실은 EQ로만, 10초 LUFS/리미터 감쇄 손실은 드라이브 게인으로만 전달.
    3) DifferentiableLimiter(미분 가능한 스테레오 링크 리미터)로 피크와 게인 감쇄를 제어.

    Returns: dict(정보)
    """
    n_fft, hop, n_mels, eps = 2048, 512, 80, 1e-8

    mix, _ = librosa.load(mix_path, sr=sr, mono=False)
    ref, _ = librosa.load(ref_path, sr=sr, mono=False)
    mix = to_stereo(np.asarray(mix, dtype=np.float32))
    ref = to_stereo(np.asarray(ref, dtype=np.float32))

    # 모노 평균 파워 스펙트럼 [1, n_freqs]
    mix_mag = np.abs(librosa.stft(mix.mean(0), n_fft=n_fft, hop_length=hop))
    ref_mag = np.abs(librosa.stft(ref.mean(0), n_fft=n_fft, hop_length=hop))
    mix_power = torch.tensor(np.mean(mix_mag ** 2, axis=1), dtype=torch.float32).unsqueeze(0)
    ref_power = torch.tensor(np.mean(ref_mag ** 2, axis=1), dtype=torch.float32).unsqueeze(0)

    # 믹싱과 동일한 DSPMatchingLoss 사용 (마스터링 대역: 20 Hz ~ 10 kHz, tone_norm='l1')
    criterion = DSPMatchingLoss(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
        tone_fmin=20.0, tone_fmax=10000.0, tone_norm="l1"
    )

    # --- 통합 마스터링: EQ 톤 + LUFS/리미터를 한 학습 루프에서 최적화 ---
    eq = DifferentiableEQ(sample_rate=sr, n_fft=n_fft, num_bands=num_bands,
                          min_freq=20.0, max_freq=10000.0,
                          gain_scale_db=gain_scale_db, hard_clamp=False)
    eq_opt = optim.Adam(eq.parameters(), lr=lr_eq)

    # 톤은 전체 곡 평균 스펙트럼으로, 음압은 각 트랙의 가장 큰 10초로 평가한다.
    # 창 선택은 최적화 전에 고정해, 반복 중 평가 구간이 바뀌며 손실이 튀지 않게 한다.
    win_sec = 10.0
    mix_start, mix_end, mix_lufs = loudest_window(mix, sr, win_sec=win_sec, hop_sec=1.0)
    ref_start, ref_end, ref_lufs = loudest_window(ref, sr, win_sec=win_sec, hop_sec=1.0)
    makeup_requested = max(0.0, ref_lufs - mix_lufs)

    limiter = DifferentiableLimiter(
        sample_rate=sr,
        ceiling_db=ceiling_db,
        ratio=limiter_ratio,
        attack_ms=limiter_attack_ms,
        release_ms=limiter_release_ms,
        knee_db=limiter_knee_db,
    )
    drive_gain = nn.Parameter(torch.tensor([makeup_requested], dtype=torch.float32))
    drive_opt = optim.Adam([drive_gain], lr=_DRIVE_LR)

    # EQ가 적용될 선택 구간을 미리 STFT로 변환한다. 창 양끝에 n_fft 문맥을 포함해
    # 매 반복에서 10초 구간 자체를 잘라 필터링할 때 생기는 경계 왜곡을 줄인다.
    context_start = max(0, mix_start - n_fft)
    context_end = min(mix.shape[1], mix_end + n_fft)
    context = torch.from_numpy(mix[:, context_start:context_end]).float()
    eval_offset = mix_start - context_start
    eval_samples = mix_end - mix_start
    stft_window = torch.hann_window(n_fft)
    context_stft = torch.stft(
        context, n_fft=n_fft, hop_length=hop, window=stft_window,
        center=True, pad_mode="constant", return_complex=True,
    )

    # LUFS target도 미분 가능한 같은 미터로 계산한다. 채널별 에너지는 BS.1770 방식으로
    # 합산하며, loudness 손실 그래프는 EQ 입력에서 detach해 드라이브 게인에만 전달한다.
    ref_eval = torch.from_numpy(ref[:, ref_start:ref_end]).float().unsqueeze(0)
    ref_target_lufs = criterion.meter.integrated_lufs_channels(ref_eval).detach()[0]
    drive_max_db = max(makeup_requested, 0.0) + 6.0

    def render_window(tone_curve_db):
        """EQ로 인한 전체 레벨 변화를 상쇄하고 평가 구간 [2, W]을 복원한다."""
        gains = torch.pow(10.0, tone_curve_db / 20.0)
        power = mix_power.squeeze(0)
        delta = 10.0 * torch.log10(
            ((gains ** 2) * power).sum() / (power.sum() + eps) + eps
        )
        curve = tone_curve_db - delta
        spectrum = context_stft * torch.pow(10.0, curve / 20.0).view(1, -1, 1)
        filtered = torch.istft(
            spectrum, n_fft=n_fft, hop_length=hop, window=stft_window,
            center=True, length=context.shape[-1],
        )
        return filtered[:, eval_offset:eval_offset + eval_samples], curve, delta

    total_steps = max(eq_iters, _DRIVE_STEPS)
    for step in range(total_steps):
        eq_opt.zero_grad()
        drive_opt.zero_grad()

        curve_db, band_gains = eq.get_eq_curve_db()
        tone_curve_db = curve_db * match_amount
        if step < eq_iters:
            filt_power = mix_power * torch.pow(10.0, tone_curve_db.unsqueeze(0) / 10.0)
            loss_tone = criterion.loss_tone_from_avg(filt_power, ref_power)
            if eq_l2 > 0.0:
                loss_tone = loss_tone + eq_l2 * torch.mean(band_gains ** 2)
            if eq_smooth > 0.0 and band_gains.numel() > 1:
                loss_tone = loss_tone + eq_smooth * torch.mean(torch.diff(band_gains) ** 2)
        else:
            loss_tone = curve_db.new_zeros(())

        eq_eval, _, _ = render_window(tone_curve_db)

        # 경사 분리: EQ 모양은 tone loss가 정하고, 아래 손실은 drive_gain만 조정한다.
        out_eval, gr_eval = limiter(eq_eval.detach(), input_gain_db=drive_gain, return_gr=True)
        out_lufs = criterion.meter.integrated_lufs_channels(out_eval.unsqueeze(0))[0]
        loss_loudness = (out_lufs - ref_target_lufs) ** 2
        max_gr_tensor = -torch.min(gr_eval["gr_tensor"])
        loss_gr = torch.relu(max_gr_tensor - max_gr_db) ** 2 * 25.0
        loss = loss_tone + loss_loudness + loss_gr
        loss.backward()

        if step < eq_iters:
            eq_opt.step()
        if step < _DRIVE_STEPS:
            drive_opt.step()
            with torch.no_grad():
                drive_gain.clamp_(min=_MIN_MAKEUP_DB, max=drive_max_db)

    # 최종 EQ 파라미터로 선택 구간을 다시 렌더링한 뒤 잔여 과도 감쇄를 제한한다.
    with torch.no_grad():
        curve_db, _ = eq.get_eq_curve_db()
        eq_eval_final, applied_curve_db_t, delta_db = render_window(curve_db * match_amount)
        for _ in range(_DRIVE_GUARD_STEPS):
            _, gr_guard = limiter(eq_eval_final, input_gain_db=float(drive_gain.item()), return_gr=True)
            if (-gr_guard["max_db"]) <= _GR_HARD_CAP_DB or float(drive_gain.item()) <= _MIN_MAKEUP_DB:
                break
            drive_gain.sub_(_DRIVE_GUARD_DB).clamp_(min=_MIN_MAKEUP_DB)

    with torch.no_grad():
        applied_curve_db = applied_curve_db_t.numpy()
        eq_level_shift_db = float(delta_db)
        gains_lin = np.power(10.0, applied_curve_db / 20.0)
        final_drive_db = float(drive_gain.item())

    # 적용된 EQ 커브 샘플(UI 차트용).
    freq_bins = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    sample_idx = np.unique(np.logspace(0, np.log10(len(freq_bins) - 1), 120).astype(int))
    eq_curve_x = [float(freq_bins[i]) for i in sample_idx]
    eq_curve_y = [float(applied_curve_db[i]) for i in sample_idx]

    # 학습된 EQ와 드라이브/리미터를 전체 곡에 적용한다.
    out = np.zeros_like(mix)
    for ch in range(mix.shape[0]):
        S = librosa.stft(mix[ch], n_fft=n_fft, hop_length=hop)
        S = S * gains_lin[:, None]
        out[ch] = librosa.istft(S, hop_length=hop, length=mix.shape[1])
    pre_makeup_tensor = torch.from_numpy(out).float()
    with torch.no_grad():
        out_tensor, gr = limiter(pre_makeup_tensor, input_gain_db=final_drive_db, return_gr=True)
        out = out_tensor.detach().cpu().numpy()
        makeup_db = final_drive_db

    sf.write(out_path, out.T, sr)

    final_lufs = loudest_lufs(out, sr, win_sec=win_sec)
    final_peak = float(np.max(np.abs(out)))
    return {
        "out_path": out_path,
        "eq_match_amount": match_amount,
        "eq_curve_x": eq_curve_x,
        "eq_curve_y": eq_curve_y,
        "eq_gain_range_db": [round(float(np.min(applied_curve_db)), 1), round(float(np.max(applied_curve_db)), 1)],
        "eq_level_shift_db": round(eq_level_shift_db, 2),   # 중립화로 상쇄한 EQ 자체의 음량 변화
        "makeup_db": round(float(makeup_db), 2),
        "makeup_requested_db": round(float(makeup_requested), 2),
        "makeup_held_back_db": round(float(max(0.0, makeup_requested - makeup_db)), 2),
        "limiter_gr_max_db": round(float(gr["max_db"]), 2),
        "limiter_gr_mean_db": round(float(gr["mean_db"]), 2),
        "limiter_active_pct": round(float(gr["active"]) * 100.0, 1),
        "max_gr_budget_db": max_gr_db,
        "window_sec": win_sec,
        "window_track_s": [round(float(mix_start) / sr, 1), round(float(mix_end) / sr, 1)],
        "window_ref_s": [round(float(ref_start) / sr, 1), round(float(ref_end) / sr, 1)],
        "ref_lufs": round(float(ref_lufs), 2),
        "final_lufs": round(float(final_lufs), 2),
        "ceiling_db": ceiling_db,
        "final_peak_db": round(float(20.0 * np.log10(final_peak + 1e-8)), 2),
    }
