import os

import librosa
import numpy as np
import soundfile as sf

from .loudness import loudest_lufs
from .preprocessing import to_stereo


def mix_with_instrumental(vocal_path, inst_path, out_path, sr=44100,
                          vocal_gain_db=0.0, vocal_offset_db=0.0,
                          inst_peak_db=-6.0, headroom_db=-1.0,
                          max_vocal_boost_db=24.0):
    """
    처리된 보컬과 반주(instrumental)를 합쳐 최종 풀믹스를 생성한다.

    - 두 트랙 모두 t=0 시작으로 가정(사용자가 반주에 맞춰 가창) → 짧은 쪽을 0 패딩해 정렬.
    - 반주는 inst_peak_db(기본 -6dBFS)로 피크 정규화해 기준 레벨(bed)을 잡는다.
    - **LUFS 기반 밸런스**: 보컬의 '가장 큰 구간 LUFS'를 반주의 '가장 큰 구간 LUFS'
      대비 (vocal_offset_db + vocal_gain_db) 만큼 위로 자동 정렬한다(ITU-R BS.1770 K-weighting).
      기본값 0.0dB 에서 보컬과 반주의 하이라이트 LUFS가 동일하게 맞춰진다.
      (peak/평균 RMS 매칭은 loudness를 정확히 반영 못해 보컬이 묻히는 문제가 있어 LUFS로 설계.)
    - 합산 후 피크가 헤드룸(기본 -1dBFS)을 넘으면 tanh 소프트 리미터로 클리핑 방지.

    Returns: dict(정보)
    """
    v, _ = librosa.load(vocal_path, sr=sr, mono=False)
    inst, _ = librosa.load(inst_path, sr=sr, mono=False)
    v = to_stereo(np.asarray(v, dtype=np.float32))
    inst = to_stereo(np.asarray(inst, dtype=np.float32))

    # 길이 정렬 (t=0 기준, 짧은 쪽 0 패딩)
    T = max(v.shape[1], inst.shape[1])
    if v.shape[1] < T:
        v = np.pad(v, ((0, 0), (0, T - v.shape[1])))
    if inst.shape[1] < T:
        inst = np.pad(inst, ((0, 0), (0, T - inst.shape[1])))

    # 반주 피크 정규화 → 기준 레벨(bed)
    inst_peak = float(np.max(np.abs(inst)))
    if inst_peak > 1e-8:
        inst = inst / inst_peak * (10.0 ** (inst_peak_db / 20.0))

    # LUFS 기반 밸런스: 보컬의 '가장 큰 구간 LUFS'를 반주의 '가장 큰 구간 LUFS' + offset 에 맞춤
    # (ITU-R BS.1770 K-weighting. RMS보다 사람이 지각하는 크기에 정확.)
    inst_lufs = loudest_lufs(inst, sr, win_sec=3.0)
    voc_lufs = loudest_lufs(v, sr, win_sec=3.0)
    target_voc_lufs = inst_lufs + vocal_offset_db + vocal_gain_db
    voc_scale_db = float(np.clip(target_voc_lufs - voc_lufs,
                                 -max_vocal_boost_db, max_vocal_boost_db))
    v = v * (10.0 ** (voc_scale_db / 20.0))

    mix = v + inst

    # 소프트 리미터 (헤드룸 초과분만 tanh 압축)
    ceiling = 10.0 ** (headroom_db / 20.0)
    peak = float(np.max(np.abs(mix)))
    if peak > ceiling:
        thresh = ceiling * 0.9
        abs_m = np.abs(mix)
        over = abs_m > thresh
        if np.any(over):
            excess = abs_m[over] - thresh
            mix[over] = np.sign(mix[over]) * (thresh + (ceiling - thresh) * np.tanh(excess / (ceiling - thresh)))

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sf.write(out_path, mix.T, sr)

    return {
        "out_path": out_path,
        "duration_sec": T / sr,
        "vocal_gain_db": vocal_gain_db,
        "inst_peak_db": inst_peak_db,
        "inst_lufs": round(inst_lufs, 2),
        "vocal_lufs_before": round(voc_lufs, 2),
        "vocal_lufs_after": round(voc_lufs + voc_scale_db, 2),
        "vocal_offset_db": round((voc_lufs + voc_scale_db) - inst_lufs, 2),
        "vocal_scale_db": round(voc_scale_db, 2),
        "final_peak": float(np.max(np.abs(mix))),
    }
