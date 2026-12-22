from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from config import TARGET_SR


def load_vocal(path: str) -> torch.Tensor:
    """모노 파형 [T]을 읽고 피크를 -6 dBFS로 맞춘다."""
    audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    normalized = (audio / (np.max(np.abs(audio)) + 1e-8)) * 0.501187
    return torch.from_numpy(normalized).float()


def save_vocal(path: str, stereo: torch.Tensor) -> None:
    """PyTorch [2, T]을 soundfile [T, 2] 순서로 저장한다."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, stereo.numpy().T, TARGET_SR)


def to_stereo(x):
    """[T] 또는 [1,T]/[2,T] → [2,T] 로 정규화."""
    if x.ndim == 1:
        return np.stack([x, x], axis=0)
    if x.shape[0] == 1:
        return np.repeat(x, 2, axis=0)
    return x[:2]


def soft_limit(y: np.ndarray, thresh: float = 0.85, ceiling: float = 0.96) -> np.ndarray:
    """tanh 소프트 리미터 — 0 dBFS 클리핑 방지."""
    peak = float(np.max(np.abs(y)))
    if peak <= 0.88:
        return y
    a = np.abs(y)
    over = a > thresh
    if np.any(over):
        y = y.copy()
        excess = a[over] - thresh
        y[over] = np.sign(y[over]) * (thresh + (ceiling - thresh) * np.tanh(excess / (ceiling - thresh)))
    return y
