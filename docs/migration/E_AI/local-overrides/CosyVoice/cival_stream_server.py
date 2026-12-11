"""Local PCM streaming bridge for LiveTalking's CosyVoice TTS adapter."""
import argparse
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party" / "Matcha-TTS"))
from cosyvoice.cli.cosyvoice import AutoModel


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("cival-cosyvoice")
app = FastAPI()
MODEL = None
PROMPT_SPEECH = None
MODEL_RATE = None
INFERENCE_LOCK = threading.Lock()
OUTPUT_RATE = 16000
CHUNK_BYTES = 640
INSTRUCT_TEXT = "请用自然、清晰、亲切的普通话表达，语速适中。<|endofprompt|>"


def _pcm_stream(text: str):
    started = time.perf_counter()
    buffer = bytearray()
    first = True
    with INFERENCE_LOCK:
        try:
            output = MODEL.inference_instruct2(
                text, INSTRUCT_TEXT, PROMPT_SPEECH, stream=True
            )
            for item in output:
                speech = item["tts_speech"].detach().float().cpu()
                if speech.ndim == 1:
                    speech = speech.unsqueeze(0)
                if speech.shape[0] > 1:
                    speech = speech.mean(dim=0, keepdim=True)
                if MODEL_RATE != OUTPUT_RATE:
                    speech = torchaudio.functional.resample(speech, MODEL_RATE, OUTPUT_RATE)
                samples = speech.squeeze(0).clamp(-1.0, 1.0).mul(32767.0).to(torch.int16).numpy()
                buffer.extend(samples.astype("<i2", copy=False).tobytes())
                while len(buffer) >= CHUNK_BYTES:
                    chunk = bytes(buffer[:CHUNK_BYTES])
                    del buffer[:CHUNK_BYTES]
                    if first:
                        LOG.info("first PCM chunk ready after %.3f s", time.perf_counter() - started)
                        first = False
                    yield chunk
            if buffer:
                if first:
                    LOG.info("first PCM chunk ready after %.3f s", time.perf_counter() - started)
                yield bytes(buffer)
            if first:
                LOG.error("CosyVoice returned no audio for a request")
        except Exception:
            LOG.exception("CosyVoice streaming inference failed")
            raise


@app.post("/tts")
def tts(text: str = Form(...)):
    if not text.strip():
        raise HTTPException(status_code=400, detail="text is required")
    return StreamingResponse(_pcm_stream(text), media_type="application/octet-stream")


def main():
    global MODEL, PROMPT_SPEECH, MODEL_RATE
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt-wav", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50001)
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve(strict=True)
    prompt_wav = Path(args.prompt_wav).resolve(strict=True)
    LOG.info("Loading CosyVoice2 weights from existing local model directory")
    MODEL = AutoModel(model_dir=str(model_dir))
    MODEL_RATE = MODEL.sample_rate
    # CosyVoice2 frontend_instruct2 calls load_wav(prompt_wav, 24000),
    # so it expects the source path rather than an already-decoded tensor.
    PROMPT_SPEECH = str(prompt_wav)
    LOG.info("CosyVoice2 model loaded; prompt audio path is ready; starting local stream listener")
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
