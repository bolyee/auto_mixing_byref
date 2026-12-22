"""외부 음원이나 모델 가중치 없이 실행하는 회귀 테스트."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from config import TARGET_SR, TrainingConfig, parse_mode
from models.chain import E2EChain
from pipeline import match_e2e
from training.trainer import Windows, forward_for_training, parameter_groups


class AutoMixTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)

    def test_modes(self):
        self.assertEqual(parse_mode("reverb"), {"eq", "comp", "reverb"})
        self.assertEqual(parse_mode("reverb_only"), {"reverb"})
        self.assertEqual(parse_mode("eq, comp"), {"eq", "comp"})
        with self.assertRaises(ValueError):
            parse_mode("unknown")

    def test_separate_gradients(self):
        model = E2EChain(active_modes=parse_mode("eq,comp,reverb"))
        self.assertEqual(list(model.reverb.parameters()), [])
        tone, dyn = forward_for_training(model, torch.randn(44100) * 0.12, None)
        torch.testing.assert_close(tone, dyn)
        tone.square().mean().backward()
        self.assertGreater(model.eq.theta.grad.abs().sum().item(), 0)
        self.assertIsNone(model.comp.raw_threshold.grad)
        model.zero_grad(set_to_none=True)
        dyn.square().mean().backward()
        self.assertIsNone(model.eq.theta.grad)
        self.assertGreater(model.comp.raw_threshold.grad.abs().item(), 0)

    def test_parameter_groups(self):
        config = TrainingConfig(lr_eq=0.03, lr_comp=0.01)
        for mode, rates in (("eq", [0.03]), ("comp", [0.01]), ("both", [0.03, 0.01]),
                            ("reverb_only", [])):
            chain = E2EChain(active_modes=parse_mode(mode))
            groups = parameter_groups(chain, config)
            self.assertEqual([group["lr"] for group in groups], rates)

    def test_independent_windows(self):
        noise = torch.randn(10 * TARGET_SR)
        silence = torch.zeros(2 * TARGET_SR)
        windows = Windows.select(torch.cat([silence, noise]), torch.cat([noise, silence]), {"comp"})
        self.assertEqual(windows.raw, (2 * TARGET_SR, 12 * TARGET_SR))
        self.assertEqual(windows.ref, (0, 10 * TARGET_SR))

    def test_files_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, ref, output = [str(Path(tmp) / f"{name}.wav") for name in ("raw", "ref", "out")]
            rng = np.random.default_rng(123)
            sf.write(raw, rng.normal(0, 0.1, TARGET_SR), TARGET_SR)
            sf.write(ref, rng.normal(0, 0.1, 2 * TARGET_SR), TARGET_SR)
            for mode, steps in (("both", 2), ("reverb_only", 0)):
                result = match_e2e(raw, ref, output, mode=mode, n_steps=2, verbose=False)
                audio, sr = sf.read(output)
                self.assertEqual(audio.shape, (TARGET_SR, 2))
                self.assertEqual(sr, TARGET_SR)
                self.assertEqual(result["e2e_data"]["steps"], steps)
                self.assertEqual(result["reverb_data"]["active"], mode == "reverb_only")
                json.dumps(result, allow_nan=False)
