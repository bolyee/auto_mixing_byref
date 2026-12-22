"""BOX 10. 최종 스테레오 출력에서 웹 차트와 평가 지표를 만든다."""

import numpy as np
import torch

from config import COMP_TRAIN_SECONDS, HOP_LENGTH, N_FFT, TARGET_SR
from training.trainer import segment


def compute_stft_crest_factor(stft_complex):
    """
    Computes Crest Factor (Peak to RMS ratio) in dB directly from STFT in a differentiable manner.
    """
    epsilon = 1e-8
    magnitude = torch.abs(stft_complex)
    env = torch.sqrt(torch.mean(magnitude ** 2, dim=0) + epsilon)
    # L10 norm to approximate peak frame RMS smoothly
    peak_env = torch.norm(env, p=10)
    rms_env = torch.sqrt(torch.mean(env ** 2) + epsilon)
    cf = 20.0 * torch.log10(peak_env / (rms_env + epsilon) + epsilon)
    return cf


def compute_stft_rms_variance(stft_complex, n_freqs=None):
    """
    Computes variance of active frames (> -45dB) directly from STFT in a differentiable manner.
    """
    epsilon = 1e-8
    magnitude = torch.abs(stft_complex)
    env = torch.sqrt(torch.mean(magnitude ** 2, dim=0) + epsilon)
    env_db = 20.0 * torch.log10(env + epsilon)
    mask = (env_db > -45.0)
    active_env = torch.masked_select(env_db, mask)
    if len(active_env) <= 1:
        return torch.tensor(0.0, device=stft_complex.device)
    return torch.var(active_env)


def _spectrum_stats(track):
    spectrum = torch.stft(
        track, N_FFT, HOP_LENGTH, window=torch.hann_window(N_FFT),
        center=True, return_complex=True,
    )
    return (float(compute_stft_crest_factor(spectrum)),
            float(compute_stft_rms_variance(spectrum, N_FFT // 2 + 1)))


def _chart(chain, criterion, raw, ref, mono, amount):
    frequencies = np.fft.rfftfreq(N_FFT, d=1.0 / TARGET_SR)
    indices = np.unique(np.logspace(0, np.log10(len(frequencies) - 1), 200).astype(int))
    curve = chain.eq_curve_db(amount)
    _, gains = chain.eq.get_eq_curve_db()
    return {
        "frequencies": criterion.tone_frequencies.tolist(),
        "raw_envelope": criterion.tone_envelope(raw).tolist(),
        "ref_envelope": criterion.tone_envelope(ref).tolist(),
        "proc_envelope": criterion.tone_envelope(mono).tolist(),
        "eq_curve_x": frequencies[indices].tolist(),
        "eq_curve_y": curve[indices].tolist(),
        "bands_x": chain.eq.bands.tolist(),
        "bands_y": gains.tolist(),
    }


def _compression(chain, meter, raw, ref, mono, windows, match_amount, attack_ms, release_ms):
    """전체 곡의 참고 지표와 학습 구간의 평가 지표를 구분한다."""
    comp_window, ref_dyn_window = windows.raw, windows.ref
    tracks = (raw, ref, mono)
    (cf_raw, rv_raw), (cf_ref, rv_ref), (cf_proc, rv_proc) = map(_spectrum_stats, tracks)
    full = [track.unsqueeze(0) for track in tracks]
    selected = [
        segment(track, window).unsqueeze(0)
        for track, window in zip(tracks, (comp_window, ref_dyn_window, comp_window))
    ]
    src_var_full, ref_var_full, shaped_var_full = (float(meter.crest_factor(t)) for t in full)
    src_var, ref_var, shaped_var = (float(meter.crest_factor(t)) for t in selected)
    lufs_raw, lufs_ref, lufs_proc = (float(meter.integrated_lufs(t)) for t in selected)
    dyn_mae = abs(shaped_var - ref_var)
    thr, ratio = chain.comp.get_params()
    gr_max_db = 0.0
    if "comp" in chain.active:
        _, reduction = chain.comp(chain.eq_output(raw, match_amount), return_gain_reduction=True)
        gr_max_db = float(reduction.min())
    return {
        "gain_reduction_max": [round(gr_max_db, 2)],
        "cf_raw": cf_raw,
        "cf_ref": cf_ref,
        "cf_proc": cf_proc,
        "cf_error": abs(cf_proc - cf_ref),
        "rms_var_raw": rv_raw,
        "rms_var_ref": rv_ref,
        "rms_var_proc": rv_proc,
        "rms_var_error": abs(rv_proc - rv_ref),
        "dynamics_error": dyn_mae,
        "src_dynamic_range": src_var,
        "ref_dynamic_range": ref_var,
        "shaped_dynamic_range": shaped_var,
        # 프론트가 `${r}:1` 로 그대로 찍으므로 여기서 반올림해 보낸다
        "ratio": round(float(ratio), 2),
        "threshold_db": round(float(thr), 1),
        "attack_ms": attack_ms,
        "release_ms": release_ms,
        # 다이내믹 지표의 기준 구간. 곡 전체가 아니라 하이라이트라는 것을 UI 가 알아야 한다.
        "dyn_scope": "highlight" if comp_window is not None else "full",
        "dyn_window_sec": (
            round(float(COMP_TRAIN_SECONDS), 1) if comp_window is not None else None
        ),
        "dyn_window_raw_s": (
            [round(comp_window[0] / TARGET_SR, 1), round(comp_window[1] / TARGET_SR, 1)]
            if comp_window is not None else None
        ),
        "dyn_window_ref_s": (
            [round(ref_dyn_window[0] / TARGET_SR, 1), round(ref_dyn_window[1] / TARGET_SR, 1)]
            if ref_dyn_window is not None else None
        ),
        # 참고용 곡 전체 다이내믹 지표. 판정 기준이 아니다(구간이 다르면 축이 다르다).
        "src_dynamic_range_full": src_var_full,
        "ref_dynamic_range_full": ref_var_full,
        "shaped_dynamic_range_full": shaped_var_full,
        "dynamics_error_full": abs(shaped_var_full - ref_var_full),
        "lufs_raw": round(lufs_raw, 2),
        "lufs_ref": round(lufs_ref, 2),
        "lufs_proc": round(lufs_proc, 2),
        "metric": "Crest Factor (True Peak dBTP - RMS dB)",
        "dyn_metric": "crest",
    }


def _reverb(chain, decay):
    active = chain.reverb is not None
    error = float(decay) if active else 0.0
    return {
        "rt60": float(chain.reverb.rt60) if active else 0.0,
        "wet": float(chain.reverb.wet) if active else 0.0,
        "loss": float(decay),
        "error_db": error,
        "similarity": float(np.clip(100.0 * np.exp(-0.05 * error), 50.0, 99.5)),
        "manual": True,
        "active": active,
    }


@torch.no_grad()
def evaluate(chain, criterion, raw, ref, output, windows, history,
             out_path, match_amount, attack_ms, release_ms):
    criterion.eval()
    mono = output.mean(dim=0)
    final = dict(history[-1]) if history else {}
    final.update(criterion.report(
        output.unsqueeze(0), ref.view(1, 1, -1), sample_rate=TARGET_SR,
        compressor=chain.comp if "comp" in chain.active else None,
    ))
    compression = _compression(
        chain, criterion.meter, raw, ref, mono, windows, match_amount, attack_ms, release_ms
    )
    reverb = _reverb(chain, final["L_decay_raw"])
    tone = final["L_tone_raw"]
    dynamics = compression["dynamics_error"]
    return {
        "status": "success",
        "output_file": out_path,
        "match_error": 0.65 * tone + 0.35 * dynamics,
        "tonal_error": tone,
        "dynamics_error": dynamics,
        "reverb_error": reverb["error_db"],
        "chart_data": _chart(chain, criterion, raw, ref, mono, match_amount),
        "compression_data": compression,
        "reverb_data": reverb,
        "e2e_data": {"steps": len(history), "loss_history": history, "final": final},
    }
