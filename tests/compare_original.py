"""원본과 새 프로젝트를 별도 프로세스로 실행해 결과 파일과 수치를 비교한다."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf


def render(project, fixtures, output, original):
    import torch

    sys.path.insert(0, str(project))
    from pipeline import match_e2e
    if original:
        from modules import master_track, mix_with_instrumental
    else:
        from audio.mastering import master_track
        from audio.mixing import mix_with_instrumental

    torch.set_num_threads(1)
    output.mkdir()
    modes = ("both", "eq", "comp", "eq,comp,reverb", "eq,reverb", "comp,reverb", "reverb", "long")
    for mode in modes:
        torch.manual_seed(13)
        raw, ref = ("spike", "spike_ref") if mode == "long" else ("raw", "ref")
        result = match_e2e(
            str(fixtures / f"{raw}.wav"), str(fixtures / f"{ref}.wav"), str(output / f"{mode}.wav"),
            mode="both" if mode == "long" else mode, n_steps=50 if mode == "both" else 3,
            verbose=False,
        )
        # 출력 경로는 각각 다르며 이전 버전의 gate_data는 항상 None이다.
        result.pop("output_file")
        result.pop("gate_data", None)
        (output / f"{mode}.json").write_text(json.dumps(result, allow_nan=False))

    mix_with_instrumental(str(output / "both.wav"), str(fixtures / "inst.wav"), str(output / "mix.wav"))
    master_track(str(output / "mix.wav"), str(fixtures / "ref.wav"), str(output / "master.wav"))


def compare(original, fixtures):
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        old, new = Path(tmp) / "old", Path(tmp) / "new"
        for project, folder in ((original, old), (root, new)):
            subprocess.run(
                [sys.executable, "-B", __file__, str(project.resolve()), str(fixtures.resolve()),
                 "--render", str(folder)],
                check=True, env={**os.environ, "NUMBA_CACHE_DIR": str(root / ".cache" / "numba")},
            )
        for path in sorted(old.glob("*.wav")):
            before, old_sr = sf.read(path)
            after, new_sr = sf.read(new / path.name)
            np.testing.assert_equal(old_sr, new_sr)
            np.testing.assert_array_equal(before, after, err_msg=path.name)
            report = path.with_suffix(".json")
            if report.exists():
                np.testing.assert_equal(json.loads(report.read_text()), json.loads((new / report.name).read_text()))
            print(f"{path.name} 일치")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--render", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.render:
        render(args.project, args.fixtures, args.render, args.render.name == "old")
    else:
        compare(args.project, args.fixtures)
