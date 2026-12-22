import numpy as np


def loudest_window(x, sr, win_sec=3.0, hop_sec=1.0):
    """가장 큰 구간을 찾아 `(start, end, lufs)` 를 돌려준다.

    측정은 ITU-R BS.1770(K-weighting + 게이팅)이다. `win_sec` 창을 `hop_sec` 간격으로
    슬라이딩하며 통합 라우드니스를 재고 최댓값 구간을 고른다.

    피크나 단순 RMS 가 아니라 라우드니스로 고르는 이유: 이 구간은 라우드니스 기반 지표
    (마스터링의 LUFS 매칭, 컴프 학습의 다이내믹 지표)를 재거나 최적화하는 데 쓰인다. 고르는 기준과
    재는 기준이 다르면 "가장 큰 대목"의 정의가 단계마다 어긋난다.

    Args:
        x: [T] 또는 [ch, T].
    Returns:
        (start, end, lufs). 신호가 창보다 짧으면 (0, T, 전체 라우드니스).
    """
    import pyloudnorm as pyln
    data = x.T if x.ndim > 1 else x  # pyloudnorm: [samples, channels] 또는 [samples]
    T = data.shape[0]
    meter = pyln.Meter(sr)
    win = int(win_sec * sr)
    hop = max(1, int(hop_sec * sr))
    if T < win:
        try:
            return 0, T, float(meter.integrated_loudness(data))
        except Exception:
            return 0, T, -70.0
    best, best_start = -np.inf, 0
    for start in range(0, T - win + 1, hop):
        seg = data[start:start + win]
        try:
            L = meter.integrated_loudness(seg)
        except Exception:
            continue
        if np.isfinite(L) and L > best:
            best, best_start = L, start
    if not np.isfinite(best):
        return 0, min(win, T), -70.0
    return best_start, best_start + win, float(best)


def loudest_lufs(x, sr, win_sec=3.0, hop_sec=1.0):
    """가장 큰 구간의 LUFS 값만 필요할 때. `loudest_window` 의 얇은 래퍼."""
    return loudest_window(x, sr, win_sec=win_sec, hop_sec=hop_sec)[2]
