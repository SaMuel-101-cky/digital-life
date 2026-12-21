"""Local CosyVoice2 HTTP bridge, adapted from the E_AI migration bundle.

POST /tts: form field text -> raw mono 16000 Hz signed little-endian PCM16.
"""
import argparse
import base64
import binascii
import io
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import wave

import anyio
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

LOG = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]

HOPS = {"legacy": (25, 2, 100), "fixed": (25, 1, 25),
        "steady": (50, 1, 50), "balanced": (25, 2, 50)}


def _next(iterator):
    return next(iterator, None)


def create_app(engine):
    app = FastAPI(title="Digital Life CosyVoice2")

    @app.get("/health")
    async def health():
        return {"ready": True, "busy": engine.lock.locked(), "mode": engine.mode,
                "sample_rate": engine.output_rate, "channels": 1, "format": "s16le"}

    @app.post("/tts")
    async def tts(text: str = Form(...), reference_wav: str = Form(""), reference_text: str = Form("")):
        if not text.strip():
            raise HTTPException(400, "text is required")
        reference = None
        if reference_wav or reference_text:
            try:
                if len(reference_wav) > 854000 or not 0 < len(reference_text.strip()) <= 4096:
                    raise ValueError
                reference = base64.b64decode(reference_wav, validate=True)
                with wave.open(io.BytesIO(reference), "rb") as wav:
                    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                        raise ValueError
                    if not 1600 <= wav.getnframes() <= 320000:
                        raise ValueError
            except (ValueError, binascii.Error, wave.Error, EOFError):
                raise HTTPException(400, "Invalid reference WAV or transcript") from None
        if not engine.lock.acquire(blocking=False):
            raise HTTPException(409, "model is busy; retry after the current request")
        iterator = None
        try:
            iterator = engine.stream_reference(text, reference, reference_text.strip()) if reference else engine.stream(text)
            first = await run_in_threadpool(_next, iterator)
            if not first:
                raise RuntimeError("model returned no audio")
        except BaseException as exc:
            with anyio.CancelScope(shield=True):
                try:
                    if iterator is not None:
                        await run_in_threadpool(iterator.close)
                finally:
                    engine.lock.release()
            if not isinstance(exc, Exception):
                raise
            LOG.exception("CosyVoice failed before its first PCM chunk")
            raise HTTPException(502, "CosyVoice inference failed; see service log") from exc

        async def chunks():
            try:
                yield first
                while True:
                    part = await run_in_threadpool(_next, iterator)
                    if part is None:
                        break
                    yield part
            finally:
                # A disconnect cancels the response task. Finish the running model
                # step before closing its generator and releasing exclusive access.
                with anyio.CancelScope(shield=True):
                    try:
                        await run_in_threadpool(iterator.close)
                    finally:
                        engine.lock.release()

        return StreamingResponse(chunks(), media_type="application/octet-stream", headers={
            "X-Audio-Format": "s16le", "X-Audio-Sample-Rate": str(engine.output_rate),
            "X-Audio-Channels": "1", "Cache-Control": "no-store",
        })

    return app


def validate_resources(model_dir, prompt_wav, wetext_dir):
    required = [model_dir / name for name in (
        "cosyvoice2.yaml", "llm.pt", "flow.pt", "hift.pt", "campplus.onnx",
        "speech_tokenizer_v2.onnx", "CosyVoice-BlankEN/config.json",
        "CosyVoice-BlankEN/model.safetensors", "CosyVoice-BlankEN/tokenizer_config.json",
        "CosyVoice-BlankEN/vocab.json", "CosyVoice-BlankEN/merges.txt")]
    required += [prompt_wav]
    required += [wetext_dir / lang / "tn" / name
                 for lang in ("zh", "en") for name in ("tagger.fst", "verbalizer.fst")]
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Missing local resources (no downloads attempted):\n" + "\n".join(missing))


class Engine:
    output_rate = 16000

    def __init__(self, model, prompt_wav, mode, prompt_text, instruct_text):
        self.model = model
        self.model_rate = model.sample_rate
        self.prompt_wav = str(prompt_wav)
        self.mode = mode
        self.prompt_text = prompt_text
        self.instruct_text = instruct_text
        self.lock = Lock()
        self.speaker_options = {}
        self.initial_hop = None
        self.chunk_policy = None
        self.flow_hook = None

    def configure_stream(self, policy, steps=10):
        """Call only between requests, with exclusive access to this engine."""
        if self.flow_hook is not None:
            self.flow_hook.remove()
            self.flow_hook = None
        if steps != 10:
            def set_steps(module, args, kwargs):
                if "n_timesteps" not in kwargs:
                    raise RuntimeError("Unsupported CosyVoice flow decoder")
                return args, dict(kwargs, n_timesteps=steps)
            self.flow_hook = self.model.model.flow.decoder.register_forward_pre_hook(
                set_steps, with_kwargs=True)
        self.chunk_policy = policy

    def cache_voice(self):
        # CosyVoice2 doubles this field in-place even during warm-up.
        self.initial_hop = getattr(self.model.model, "token_hop_len", None)
        prompt = self.instruct_text
        if self.mode == "zero-shot":
            prompt = self.model.frontend.text_normalize(self.prompt_text, split=False)
        self.model.add_zero_shot_spk(prompt, self.prompt_wav, "chat_reference")
        self.speaker_options = {"zero_shot_spk_id": "chat_reference"}

    def stream_reference(self, text, reference, transcript):
        with TemporaryDirectory() as directory:
            wav = Path(directory) / "reference.wav"
            wav.write_bytes(reference)
            yield from self.stream(text, prompt=(transcript, str(wav)))

    def stream(self, text, prompt=None):
        import numpy as np
        import soxr
        if self.chunk_policy:
            core = self.model.model
            core.token_hop_len, core.stream_scale_factor, core.token_max_hop_len = HOPS[self.chunk_policy]
        elif self.initial_hop is not None:
            self.model.model.token_hop_len = self.initial_hop
        if prompt:
            output = self.model.inference_zero_shot(text, *prompt, stream=True)
        elif self.mode == "zero-shot":
            output = self.model.inference_zero_shot(text, self.prompt_text, self.prompt_wav,
                                                    stream=True, **self.speaker_options)
        else:
            output = self.model.inference_instruct2(text, self.instruct_text, self.prompt_wav,
                                                    stream=True, **self.speaker_options)
        resampler = soxr.ResampleStream(self.model_rate, self.output_rate, 1, dtype="float32")
        try:
            for item in output:
                speech = item["tts_speech"].detach().float().cpu().numpy()
                if speech.ndim > 1:
                    speech = speech.mean(axis=0)
                samples = resampler.resample_chunk(np.ascontiguousarray(speech))
                if samples.size:
                    yield (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
            tail = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
            if tail.size:
                yield (np.clip(tail, -1, 1) * 32767).astype("<i2").tobytes()
        finally:
            # The pinned upstream releases request dictionaries and joins its LLM
            # thread only after exhaustion, not on GeneratorExit. Drain remaining
            # model output before making the instance available again.
            try:
                for _ in output:
                    pass
            finally:
                output.close()


def load_engine(args):
    model_dir = args.model_dir.resolve()
    prompt_wav = args.prompt_wav.resolve()
    wetext_dir = args.wetext_dir.resolve()
    validate_resources(model_dir, prompt_wav, wetext_dir)
    prompt_text = ""
    if args.mode == "zero-shot":
        if args.prompt_text_file is None:
            raise ValueError("--prompt-text-file is required for zero-shot mode")
        prompt_text = args.prompt_text_file.read_text(encoding="utf-8-sig").strip()
        if not prompt_text:
            raise ValueError("Reference transcript is empty")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(args.cosyvoice_root.resolve(strict=True)))
    sys.path.insert(0, str(args.cosyvoice_root.resolve() / "third_party" / "Matcha-TTS"))
    # Block ModelScope downloads, including implicit frontend fallback calls.
    LOG.info("Loading local frontend and model dependencies")
    import modelscope
    def offline_download(*_args, **_kwargs):
        raise RuntimeError("Model downloads disabled; provide existing local weights")
    modelscope.snapshot_download = offline_download
    import wetext.wetext as wetext_module
    def local_wetext(model_id, *_args, **_kwargs):
        if model_id != "pengzhendong/wetext":
            return offline_download()
        return str(wetext_dir)
    wetext_module.snapshot_download = local_wetext
    from cosyvoice.cli.cosyvoice import CosyVoice2
    LOG.info("Loading CosyVoice2 weights from %s", model_dir)
    model = CosyVoice2(str(model_dir), fp16=args.fp16)
    if getattr(args, "token_graph", False):
        from integrations.cosyvoice.decoder import install
        try:
            if not install(model.model):
                LOG.warning("Unsupported CosyVoice token graph, using upstream decoder")
        except (RuntimeError, TypeError, ImportError, AttributeError, ValueError):
            LOG.exception("Using upstream decoder after token graph setup failure")
    if model.frontend.text_frontend != "wetext":
        raise RuntimeError("Local WeText frontend did not initialize; inspect its FST resources")
    engine = Engine(model, prompt_wav, args.mode, prompt_text, args.instruct_text)
    cache_voice = bool(getattr(args, "cache_voice", False))
    if cache_voice:
        engine.cache_voice()
    if getattr(args, "chunk_policy", None):
        engine.configure_stream(args.chunk_policy, args.flow_steps)
    if cache_voice:
        LOG.info("Warming up cached voice")
        if not sum(len(chunk) for chunk in engine.stream("你好，很高兴见到你。")):
            raise RuntimeError("Voice warm-up returned no PCM")
    return engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--cosyvoice-root", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--prompt-wav", type=Path)
    parser.add_argument("--prompt-text-file", type=Path)
    parser.add_argument("--wetext-dir", type=Path)
    parser.add_argument("--mode", choices=("instruct2", "zero-shot"), default="instruct2")
    parser.add_argument("--instruct-text", default="请用自然、清晰、亲切的普通话表达，语速适中。<|endofprompt|>")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--cache-voice", action="store_true")
    parser.add_argument("--token-graph", action="store_true")
    parser.add_argument("--chunk-policy", choices=HOPS)
    parser.add_argument("--flow-steps", type=int, choices=(5, 6, 8, 10), default=10)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9881)
    args = parser.parse_args()
    root = args.local_root.resolve()
    args.cosyvoice_root = args.cosyvoice_root or root / "local_models/repos/tts/CosyVoice"
    args.model_dir = args.model_dir or args.cosyvoice_root / "pretrained_models/CosyVoice2-0.5B"
    args.prompt_wav = args.prompt_wav or root / "test_assets/tts/reference_demo/reference.wav"
    args.wetext_dir = args.wetext_dir or root / "local_models/models/wetext"
    logging.basicConfig(level=logging.INFO)
    engine = load_engine(args)
    import uvicorn
    uvicorn.run(create_app(engine), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
