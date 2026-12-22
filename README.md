# AutoMix

레퍼런스 보컬의 음색과 다이내믹스를 분석해 내 보컬의 **EQ와 컴프레서**를 자동으로 조절하는 PyTorch 기반 웹 앱입니다. 보컬과 레퍼런스를 업로드하면 처리 전후의 소리를 듣고 EQ 곡선과 압축량을 비교할 수 있습니다.

보컬 한 쌍마다 기본 50회 최적화를 수행합니다. 음색 오차로 EQ 17개 밴드를, 크레스트 팩터 차이로 컴프레서의 Threshold를 조절합니다. 리버브의 RT60과 Wet은 사용자가 직접 설정합니다.

## 빠른 시작

Python 3.10 또는 3.11과 Bash 환경을 권장합니다.

```bash
git clone https://github.com/bolyee/auto_mixing_byref.git
cd auto_mixing_byref
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run.sh
```

[로컬 웹 화면](http://127.0.0.1:8000)에서 내 보컬과 레퍼런스를 선택하세요. 레퍼런스가 완성된 곡이라면 보컬 분리를 켤 수 있습니다. 반주 합산과 마스터링은 선택 사항입니다.

- 처음 보컬을 분리할 때 Hybrid Demucs 가중치를 다운로드합니다. 일부 압축 음원은 FFmpeg가 필요합니다.
- 업로드와 결과는 각각 `data/uploads`와 `data/outputs`에 저장합니다. 로컬 실행용이며 서버에서 `/data` 경로로 파일을 제공합니다.

## 코드 구조

| 경로 | 역할 |
|---|---|
| [pipeline.py](pipeline.py) | 입력부터 최종 WAV 저장까지의 전체 흐름 |
| [config.py](config.py) | 처리 모드, 분석 설정, 학습률 |
| [models/](models/) | EQ, 컴프레서, 수동 리버브, 리미터 |
| [training/](training/) | 학습 루프, 손실 함수, 음량 측정 |
| [audio/](audio/) | 전처리, 평가, 보컬 분리, 반주 합산, 마스터링 |
| [main.py](main.py) · [static/](static/) | FastAPI 서버와 웹 화면 |

학습 과정을 보려면 [match_e2e](pipeline.py#L20)에서 시작해 [train](training/trainer.py#L81)과 [forward_for_training](training/trainer.py#L48)을 따라가세요.

<details>
<summary>처리 단계별 코드와 경사 분리 원리</summary>

## 코드 읽는 순서

먼저 [pipeline.py의 match_e2e](pipeline.py)를 한 번 읽고, [training/trainer.py의 train](training/trainer.py)으로 들어가면 학습 루프를 따라갈 수 있다.

| BOX | 파일과 함수 | 확인할 내용 |
|---|---|---|
| 1~2 | [config.py](config.py) · parse_mode, TrainingConfig | 활성 효과와 학습 설정 |
| 3 | [audio/preprocessing.py](audio/preprocessing.py) · load_vocal | 44.1 kHz 모노, 피크 −6 dBFS, 파형 [T] |
| 4 | [models/chain.py](models/chain.py) · E2EChain | STFT → EQ → iSTFT → 컴프레서 → 선택한 리버브 |
| 5 | [training/losses.py](training/losses.py) · DSPMatchingLoss | 전체 음색과 하이라이트의 다이내믹스 비교 |
| 6~7 | [training/trainer.py](training/trainer.py) · parameter_groups, Windows.select | 학습률 지정, 두 보컬에서 각각 가장 큰 10초 선택 |
| 8-1~3 | [training/trainer.py](training/trainer.py) · train, forward_for_training | 매 스텝 기울기를 비우고 두 미분 경로를 분리 |
| 8-4 | [training/losses.py](training/losses.py) · tone_loss, dyn_loss | 평균 mel dB 차이와 크레스트 팩터 차이. EQ 페널티는 trainer.eq_penalty에서 계산 |
| 8-5 | [training/trainer.py](training/trainer.py) · train | 각 손실에 backward를 호출한 뒤 Adam으로 한 번 갱신 |
| 9 | [pipeline.py](pipeline.py) · render | 기울기 추적을 끄고 스테레오 [2, T] 생성 |
| 10 | [audio/metrics.py](audio/metrics.py) · evaluate | 최종 파형의 음색, 다이내믹스, 잔향, 차트와 학습 이력 반환 |

### 파라미터와 경사

- [EQ](models/equalizer.py)는 기본 17개 밴드의 theta를 학습한다. 200 Hz 이상 10 kHz 미만을 조절한다. 기본 배율 15는 보컬 게인의 절대 상한이 아니다. 큰 게인과 인접 밴드 차이에 페널티를 부과한다.
- [컴프레서](models/compressor.py)는 raw_threshold 한 개를 학습한다. Ratio는 기본 10 대 1로 고정한다. [어택과 릴리즈](models/ballistics.py)의 역전파는 리미터와 공유한다.
- 음색 경로에서는 컴프레서 Threshold를 고정하고, 다이내믹스 경로에서는 EQ 출력을 detach한다. 크레스트 팩터는 True Peak dBTP에서 RMS dB를 뺀 값이다. 구간 선택에 쓰는 LUFS와 구분한다.
- [수동 리버브](models/reverb.py)는 한 번 만든 스테레오 임펄스 응답을 재사용한다. RT60과 Wet은 고정 버퍼다. 효과가 켜지면 학습 중에도 잔향을 거친 출력으로 오차를 구한다. [감쇠 지표](audio/decay.py)는 최종 평가에서만 사용한다.
- [main.py](main.py)는 입력을 받아 선택에 따라 [보컬 분리](audio/separation.py), 보컬 매칭, [반주 합산](audio/mixing.py), [마스터링](audio/mastering.py)을 실행한다. 마스터링에는 별도의 EQ와 [리미터](models/limiter.py)가 있다.

</details>

## Python에서 직접 실행

```python
from pipeline import match_e2e

result = match_e2e("raw.wav", "ref.wav", "data/outputs/demo.wav", mode="both")
print(result["tonal_error"], result["dynamics_error"])
```

`both`는 EQ와 컴프레서를 함께 사용합니다. `eq`, `comp`, `reverb_only`로 효과를 하나씩 선택하거나 `eq,comp,reverb`처럼 조합할 수 있습니다. 기존 API의 `reverb`는 세 효과 전체를 의미합니다.

## 테스트

```bash
bash run.sh -m unittest discover -v
```

합성 음원으로 경사 분리, 파라미터 그룹, 구간 선택, 파일 저장, 리버브 단독 처리와 마스터링 요청을 확인합니다. 이전 버전과 동일한 입력을 비교하는 절차는 [테스트 안내](tests/README.md)에 정리했습니다.
