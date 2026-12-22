# 원본과 결과 비교

기존 프로젝트와 검증용 WAV 파일이 있는 경우 [compare_original.py](compare_original.py)를 실행합니다. 이 파일들은 저장소에 포함하지 않습니다.

```bash
bash run.sh tests/compare_original.py /path/to/original /path/to/fixtures
```

원본에는 `pipeline.py`, `modules.py`, `losses.py`가 있어야 합니다. 검증 폴더에는 `raw.wav`, `ref.wav`, `spike.wav`, `spike_ref.wav`, `inst.wav`를 준비합니다.

원본과 새 버전을 별도 프로세스에서 같은 시드와 CPU 스레드 수로 실행한다. 결과는 임시 폴더에만 저장한다.

Python 3.9.6, torch 및 torchaudio 2.8.0 환경에서 보컬 8개 사례와 반주 합산, 마스터링의 출력 WAV 10개가 원본과 샘플 단위로 일치했다. 보컬 결과 딕셔너리는 출력 경로와 삭제한 gate_data를 제외하고 비교했다. 기본 모드는 50회, 나머지 보컬 사례는 3회 반복했다. 리버브는 무작위 노이즈를 사용하므로 시드를 맞추지 않으면 실행마다 달라진다.
