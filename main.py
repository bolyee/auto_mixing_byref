"""웹 요청을 파일과 설정으로 변환하고 보컬 처리, 반주 합산, 마스터링을 연결한다."""

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from audio.mastering import master_track
from audio.mixing import mix_with_instrumental
from audio.separation import separate_vocals
from config import VOCAL_EQ_BANDS, COMP_RATIO, parse_mode
from pipeline import match_e2e

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
for directory in (UPLOADS_DIR, OUTPUTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DDSP Vocal Auto Equalizer")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def read_index():
    return FileResponse(STATIC_DIR / "index.html")


class SessionFiles:
    """요청별 입출력 경로를 한 곳에서 관리한다."""

    def __init__(self):
        self.session_id = uuid.uuid4().hex
        self.paths = {}
        self.urls = {}

    def _allocate(self, name, directory, suffix):
        filename = f"{name}_{self.session_id}{suffix}"
        path = Path(directory) / filename
        self.paths[name] = path
        self.urls[name] = f"/data/{Path(directory).name}/{filename}"
        return str(path)

    def upload(self, name, audio):
        suffix = Path(audio.filename or "").suffix.lower()
        if suffix not in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            raise HTTPException(400, "WAV, MP3, FLAC, OGG, M4A 파일을 사용해 주세요.")
        path = self._allocate(name, UPLOADS_DIR, suffix)
        with open(path, "wb") as stream:
            shutil.copyfileobj(audio.file, stream)
        return path

    def output(self, name):
        return self._allocate(name, OUTPUTS_DIR, ".wav")

    def cleanup(self):
        for path in self.paths.values():
            path.unlink(missing_ok=True)


@app.post("/api/match-eq")
def api_match_eq(
    raw_vocal: UploadFile = File(...),
    ref_vocal: UploadFile = File(...),
    # EQ 밴드 수. 밴드는 200 Hz~10 kHz 로그 등간격이다(그 밖은 L_tone 평가 대역 Ω 밖).
    # 기본값은 `config.VOCAL_EQ_BANDS` 와 같아야 한다 — UI 슬라이더 기본도 17 이다.
    num_bands: int = Form(VOCAL_EQ_BANDS, ge=2),
    # EQ 정규화(페널티) 계수 — 밴드 게인의 크기/거칠기를 억제한다.
    #   eq_l2:     mean(g^2) 페널티. 크면 전체 부스트/컷 폭이 작아진다.
    #   eq_smooth: mean(diff(g)^2) 페널티. 크면 인접 밴드 간 요철이 줄어 커브가 매끈해진다.
    eq_l2: float = Form(0.1),
    eq_smooth: float = Form(0.1),
    # 컴프 ratio. 학습하지 않는 설정값(1=무압축, 10=기본값, 큰 값=리미터).
    comp_ratio: float = Form(COMP_RATIO),
    # 컴프 threshold 가 신호 아래로 내려가는 것을 막는 정규화 가중치. 0이면 비활성.
    comp_thresh_weight: float = Form(0.0),
    match_amount: float = Form(1.0),
    match_volume: bool = Form(False),
    comp_amount: float = Form(1.0),
    mode: str = Form("both"),
    instrumental: UploadFile = File(None),
    vocal_gain_db: float = Form(-2.0),
    separate_ref: bool = Form(False),
    master: bool = Form(True),
    e2e_steps: int = Form(50),
    # 수동으로 지정하는 리버브 시간과 혼합 비율.
    manual_rt60: float = Form(1.0),
    manual_wet: float = Form(0.2)
):
    try:
        parse_mode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    files = SessionFiles()
    try:
        raw = files.upload("raw", raw_vocal)
        song = files.upload("ref_song", ref_vocal)
        inst = None
        if instrumental and instrumental.filename:
            inst = files.upload("instrumental", instrumental)

        # 보컬 매칭에는 선택적으로 분리한 보컬을, 마스터링에는 원곡을 쓴다.
        reference = song
        if separate_ref:
            reference = files.output("ref")
            separate_vocals(song, reference)
        else:
            files.urls["ref"] = files.urls["ref_song"]

        processed = files.output("processed")
        penalties = dict(eq_l2=eq_l2, eq_smooth=eq_smooth, comp_ratio=comp_ratio,
                         comp_thresh_weight=comp_thresh_weight)
        result = match_e2e(
            raw, reference, processed, num_bands=num_bands, mode=mode,
            match_amount=match_amount, match_volume=match_volume,
            comp_amount=comp_amount, n_steps=e2e_steps,
            manual_rt60=manual_rt60, manual_wet=manual_wet, **penalties,
        )

        # 같은 반주와 보컬 게인으로 처리 전후를 비교한다.
        fullmix_info = mastering_info = None
        master_source = processed
        if inst:
            master_source = files.output("full_mix")
            fullmix_info = mix_with_instrumental(
                processed, inst, master_source, vocal_gain_db=vocal_gain_db
            )
            mix_with_instrumental(raw, inst, files.output("full_mix_raw"), vocal_gain_db=vocal_gain_db)
        if master:
            mastering_info = master_track(master_source, song, files.output("full_mix_mastered"))

        return {
            "status": "success",
            "engine": "e2e",
            "penalties": penalties,
            "audio_urls": files.urls,
            "separated_ref": separate_ref,
            "match_error": result["match_error"],
            "tonal_error": result["tonal_error"],
            "dynamics_error": result["dynamics_error"],
            "reverb_error": result["reverb_error"],
            "chart_data": result["chart_data"],
            "compression_data": result["compression_data"],
            "reverb_data": result["reverb_data"],
            "fullmix_data": fullmix_info,
            "mastering_data": mastering_info,
        }
    except HTTPException:
        files.cleanup()
        raise
    except Exception as exc:
        files.cleanup()
        raise HTTPException(500, f"오디오 처리 실패: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
