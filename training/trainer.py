"""BOX 6~8. 학습 구간을 고르고 EQ와 컴프레서를 각각 최적화한다."""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from audio.loudness import loudest_window
from config import COMP_TRAIN_SECONDS, TARGET_SR, TrainingConfig
from models.chain import E2EChain
from .losses import DSPMatchingLoss

Window = Optional[Tuple[int, int]]


@dataclass(frozen=True)
class Windows:
    """샘플 인덱스 [start, end). None이면 곡 전체를 사용한다."""
    raw: Window = None
    ref: Window = None

    @staticmethod
    def select(raw, ref, active):
        if "comp" not in active or COMP_TRAIN_SECONDS is None:
            return Windows()

        def loudest(track):
            start, end, _ = loudest_window(track.numpy(), TARGET_SR, win_sec=COMP_TRAIN_SECONDS)
            return start, end

        return Windows(loudest(raw), loudest(ref))


def segment(track: torch.Tensor, window: Window) -> torch.Tensor:
    return track if window is None else track[window[0]:window[1]]


def parameter_groups(chain: E2EChain, config: TrainingConfig):
    """BOX 6. 각 그룹에 학습률을 지정한다. 수동 리버브는 제외한다."""
    groups = []
    if "eq" in chain.active:
        groups.append({"params": chain.eq.parameters(), "lr": config.lr_eq})
    if "comp" in chain.active:
        groups.append({"params": chain.comp.parameters(), "lr": config.lr_comp})
    return groups


def forward_for_training(chain: E2EChain, raw: torch.Tensor, window: Window):
    """BOX 8-2~3. 음색은 전체 [T], 다이내믹스는 선택한 구간 [W]으로 비교한다."""
    eq_output = chain.eq_output(raw)
    tone = dynamics = None

    def listen(signal):
        if chain.reverb is None:
            return signal
        return chain.apply_reverb(signal).mean(dim=0)

    if "eq" in chain.active:
        # 컴프레서의 효과는 듣되 음색 손실이 Threshold를 움직이지 않게 한다.
        tone = eq_output
        if "comp" in chain.active:
            tone = chain.comp(tone, detach_params=True)
        tone = listen(tone)

    if "comp" in chain.active:
        # 구간 앞의 잔향과 컴프레서 상태까지 반영한 뒤 자른다.
        processed = listen(chain.comp(eq_output.detach()))
        dynamics = segment(processed, window)

    return tone, dynamics


def eq_penalty(gains, config):
    """큰 게인과 인접 밴드 사이의 급격한 변화에 비용을 더한다."""
    penalty = config.eq_l2 * torch.mean(gains ** 2)
    if gains.numel() > 1:
        penalty = penalty + config.eq_smooth * torch.mean(torch.diff(gains) ** 2)
    return penalty


def train(chain: E2EChain, criterion: DSPMatchingLoss, raw: torch.Tensor,
          ref: torch.Tensor, config: TrainingConfig):
    """BOX 6~8. chain을 직접 갱신하고 스텝별 손실과 평가 구간을 반환한다."""
    groups = parameter_groups(chain, config)
    windows = Windows.select(raw, ref, chain.active)
    if not groups:
        return [], windows

    # BOX 7. [B=1, C=1, T] 타깃은 스텝 간 공유해 레퍼런스 분석을 재사용한다.
    target = ref.view(1, 1, -1)
    target_dyn = segment(ref, windows.ref).view(1, 1, -1)
    optimizer = torch.optim.Adam(groups)
    history = []

    for step in range(config.n_steps):
        optimizer.zero_grad()
        tone, dynamics = forward_for_training(chain, raw, windows.raw)
        record = {}

        # BOX 8-4~5. 두 그래프는 분리돼 있으므로 각각 역전파한 뒤 함께 갱신한다.
        if tone is not None:
            tone_loss, metrics = criterion.tone_loss(tone.unsqueeze(0), target)
            record.update(metrics)
            if config.eq_l2 > 0 or config.eq_smooth > 0:
                _, gains = chain.eq.get_eq_curve_db()
                penalty = eq_penalty(gains, config)
                tone_loss = tone_loss + penalty
                record["L_eq_reg"] = float(penalty.detach())
            tone_loss.backward()

        if dynamics is not None:
            dyn_loss, metrics = criterion.dyn_loss(
                dynamics.unsqueeze(0), target_dyn, compressor=chain.comp
            )
            record.update(metrics)
            dyn_loss.backward()

        optimizer.step()
        history.append(record)
        if config.verbose and (step % 25 == 0 or step + 1 == config.n_steps):
            values = " ".join(f"{key}={value:.3f}" for key, value in record.items())
            print(f"[AutoMix] {step + 1}/{config.n_steps} {values}")

    return history, windows
