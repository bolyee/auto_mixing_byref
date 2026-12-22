"""FastAPI에 실제 multipart 요청을 보내고 임시 폴더의 결과를 확인한다."""

import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import main


async def post_audio(mode, mix=False):
    buffer = io.BytesIO()
    sf.write(buffer, np.random.default_rng(3).normal(0, 0.1, 44100), 44100, format="WAV")
    body = bytearray()
    names = ["raw_vocal", "ref_vocal"]
    if mix:
        names.append("instrumental")
    for name in names:
        body.extend(f'--audio\r\nContent-Disposition: form-data; name="{name}"; filename="a.wav"\r\n'
                    'Content-Type: audio/wav\r\n\r\n'.encode())
        body.extend(buffer.getvalue() + b"\r\n")
    for name, value in {"mode": mode, "master": str(mix).lower(), "e2e_steps": "1"}.items():
        body.extend(f'--audio\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(b"--audio--\r\n")
    scope = {
        "type": "http", "method": "POST", "path": "/api/match-eq", "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=audio")],
    }
    messages = []

    async def receive():
        return {"type": "http.request", "body": bytes(body), "more_body": False}

    async def send(message):
        messages.append(message)

    await main.app(scope, receive, send)
    return messages[0]["status"], json.loads(messages[-1]["body"])


class WebTests(unittest.TestCase):
    def test_reverb_only_request(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(main, UPLOADS_DIR=tmp, OUTPUTS_DIR=tmp):
            status, result = asyncio.run(post_audio("reverb_only"))
            self.assertEqual(status, 200)
            self.assertTrue(result["reverb_data"]["active"])
            self.assertEqual(result["chart_data"]["bands_y"], [0.0] * 17)
            self.assertEqual(result["compression_data"]["gain_reduction_max"], [0.0])
            for url in result["audio_urls"].values():
                self.assertTrue((Path(tmp) / Path(url).name).is_file())

    def test_full_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads, outputs = Path(tmp) / "uploads", Path(tmp) / "outputs"
            uploads.mkdir()
            outputs.mkdir()
            with patch.multiple(main, UPLOADS_DIR=uploads, OUTPUTS_DIR=outputs):
                status, result = asyncio.run(post_audio("eq,comp", mix=True))
            self.assertEqual(status, 200)
            urls = result["audio_urls"]
            self.assertTrue({"full_mix_raw", "full_mix", "full_mix_mastered"} <= urls.keys())
            for url in urls.values():
                self.assertTrue((Path(tmp) / url.removeprefix("/data/")).is_file())
