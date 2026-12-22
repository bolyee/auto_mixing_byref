"""보컬 분석과 학습, 결과 평가가 공유하는 기본값."""
from dataclasses import dataclass
from typing import FrozenSet, Optional

TARGET_SR = 44100
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 80

# EQ로 바꿀 수 있는 주파수만 음색 손실에 반영한다.
VOCAL_EQ_MIN_FREQ = 200.0
VOCAL_EQ_MAX_FREQ = 10000.0
VOCAL_EQ_BANDS = 17
COMP_RATIO = 10.0
COMP_TRAIN_SECONDS: Optional[float] = 10.0


def parse_mode(mode: str) -> FrozenSet[str]:
    """기존 API의 reverb는 세 효과 전체를 뜻한다. 웹 단독 선택은 reverb_only다."""
    presets = {"both": "eq,comp", "reverb": "eq,comp,reverb", "reverb_only": "reverb"}
    names = presets.get(mode, mode).split(",")
    active = frozenset(name.strip() for name in names if name.strip())
    if not active or not active.issubset({"eq", "comp", "reverb"}):
        raise ValueError(f"지원하지 않는 처리 모드: {mode}")
    return active


@dataclass(frozen=True)
class TrainingConfig:
    n_steps: int = 50
    lr_eq: float = 0.05
    lr_comp: float = 0.05
    eq_l2: float = 0.1
    eq_smooth: float = 0.1
    comp_thresh_weight: float = 0.0
    verbose: bool = True
