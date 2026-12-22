"""AutoMix 보컬 처리 진입점. 웹 서버 없이도 match_e2e()를 호출할 수 있다."""

from typing import Optional

import torch

from audio.metrics import evaluate
from audio.preprocessing import load_vocal, save_vocal, soft_limit
from config import (
    COMP_RATIO, HOP_LENGTH, N_FFT, N_MELS, TARGET_SR, VOCAL_EQ_BANDS,
    VOCAL_EQ_MAX_FREQ, VOCAL_EQ_MIN_FREQ, TrainingConfig, parse_mode,
)
from models.chain import E2EChain
from training.losses import DSPMatchingLoss
from training.trainer import train

__all__ = ["match_e2e", "E2EChain"]


def match_e2e(
    raw_path: str, ref_path: str, out_path: str,
    manual_rt60: float = 1.0, manual_wet: float = 0.3,
    inst_path: Optional[str] = None, num_bands: int = VOCAL_EQ_BANDS,
    match_amount: float = 1.0, match_volume: bool = False,
    gain_scale_db: float = 15.0, comp_amount: float = 1.0,
    mode: str = "both", n_steps: int = 50,
    attack_ms: float = 0.5, release_ms: float = 120.0, comp_ratio: float = COMP_RATIO,
    lr_eq: float = 0.05, lr_comp: float = 0.05,
    eq_l2: float = 0.1, eq_smooth: float = 0.1, comp_thresh_weight: float = 0.0,
    verbose: bool = True, max_gain_db: Optional[float] = None,
) -> dict:
    """보컬을 최적화해 WAV로 저장하고 차트, 지표, 학습 기록을 반환한다.

    기존 호출 호환용 inst_path는 무시한다. 반주 합산은 audio.mixing에서 처리한다.
    max_gain_db는 gain_scale_db의 이전 이름이며 보컬 EQ의 배율을 지정한다.
    """
    # BOX 1~3. 설정과 입력 데이터 [T]
    active = parse_mode(mode)
    config = TrainingConfig(
        n_steps=n_steps, lr_eq=lr_eq, lr_comp=lr_comp, eq_l2=eq_l2,
        eq_smooth=eq_smooth, comp_thresh_weight=comp_thresh_weight, verbose=verbose,
    )
    raw, ref = load_vocal(raw_path), load_vocal(ref_path)

    # BOX 4~5. EQ와 음색 손실은 같은 주파수 대역을 사용한다.
    chain = E2EChain(
        active_modes=active, num_bands=num_bands, comp_ratio=comp_ratio,
        gain_scale_db=gain_scale_db if max_gain_db is None else max_gain_db,
        attack_ms=attack_ms, release_ms=release_ms,
        manual_rt60=manual_rt60, manual_wet=manual_wet,
    )
    criterion = DSPMatchingLoss(
        sample_rate=TARGET_SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS,
        tone_fmin=VOCAL_EQ_MIN_FREQ, tone_fmax=VOCAL_EQ_MAX_FREQ,
        comp_thresh_weight=config.comp_thresh_weight if "comp" in active else 0.0,
    )

    # BOX 6~8. 같은 보컬을 반복해서 사용하며 chain의 설정을 갱신한다.
    history, windows = train(chain, criterion, raw, ref, config)

    # BOX 9~10. 최종 설정을 원본에 한 번 적용하고 저장할 파형을 평가한다.
    output = render(chain, raw, ref, match_amount, comp_amount, match_volume)
    save_vocal(out_path, output)
    return evaluate(
        chain, criterion, raw, ref, output, windows, history,
        out_path, match_amount, attack_ms, release_ms,
    )


@torch.no_grad()
def render(chain, raw, ref, eq_amount, comp_amount, match_volume):
    """[T] → [2, T]. 필요하면 RMS를 맞춘 뒤 피크를 부드럽게 제한한다."""
    chain.eval()
    output = chain(raw, eq_amount=eq_amount, comp_amount=comp_amount)
    if match_volume:
        current = torch.sqrt(torch.mean(output ** 2) + 1e-8)
        target = torch.sqrt(torch.mean(ref ** 2) + 1e-8)
        output = output * (target / current)
    return torch.from_numpy(soft_limit(output.cpu().numpy())).contiguous()
