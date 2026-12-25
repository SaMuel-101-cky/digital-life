"""Zero-dependency HTTP bridge exposing any supplement TTS engine as 16 kHz mono PCM16.

Implements the exact HTTP contract consumed by ``integrations/cosyvoice/adapter.py``:
- ``GET /health`` -> JSON status (``ready``, ``busy``, ``mode``, ``sample_rate``, ``channels``, ``format``)
- ``POST /tts`` (``application/x-www-form-urlencoded`` with ``text``) -> streamed raw 16 kHz mono s16le PCM.

Uses Python's standard library ``ThreadingHTTPServer`` so every TTS Conda environment
(including minimal CPU ONNX environments without FastAPI/Uvicorn) can serve E2E directly.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from math import gcd
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs

import numpy as np

from .engines import NEW_TTS_CASES, NEW_TTS_SLUGS, get_tts_spec, load_tts_engine

LOG = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]


class _ChunkResampler:
    """Incrementally resamples float32 mono audio to 16 kHz using the best available backend."""

    def __init__(self, input_rate: int, output_rate: int = 16000):
        self.input_rate = int(input_rate)
        self.output_rate = int(output_rate)
        self._soxr = None
        if self.input_rate != self.output_rate:
            try:
                import soxr
                self._soxr = soxr.ResampleStream(self.input_rate, self.output_rate, 1, dtype="float32")
            except ImportError:
                self._soxr = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not arr.size or self.input_rate == self.output_rate:
            return arr
        if self._soxr is not None:
            return np.asarray(self._soxr.resample_chunk(np.ascontiguousarray(arr)), dtype=np.float32)
        try:
            from scipy.signal import resample_poly
            divisor = gcd(self.input_rate, self.output_rate)
            up = self.output_rate // divisor
            down = self.input_rate // divisor
            return np.asarray(resample_poly(arr, up, down), dtype=np.float32)
        except ImportError:
            import torch
            import torchaudio
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
            out = torchaudio.functional.resample(tensor, self.input_rate, self.output_rate)
            return out.squeeze(0).numpy().astype(np.float32, copy=False)

    def flush(self) -> np.ndarray:
        if self._soxr is not None:
            return np.asarray(
                self._soxr.resample_chunk(np.empty(0, dtype=np.float32), last=True),
                dtype=np.float32,
            )
        return np.empty(0, dtype=np.float32)


def _to_float32_mono(samples: Any) -> np.ndarray:
    arr = np.asarray(samples).reshape(-1)
    if arr.dtype.kind in ("i", "u"):
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32, copy=False)
    return arr


def _float_to_s16le(samples: np.ndarray) -> bytes:
    if not samples.size:
        return b""
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class GenericPCMEngine:
    """Wraps a ``synthesize(text) -> Iterator[(sr, samples)]`` callable as a 16 kHz PCM stream."""

    output_rate = 16000

    def __init__(self, mode: str, synthesize: Callable[[str], Iterator[tuple[int, Any]]], metadata: dict[str, Any] | None = None):
        self.mode = mode
        self._synthesize = synthesize
        self.metadata = metadata or {}
        self.lock = Lock()

    def stream(self, text: str) -> Iterator[bytes]:
        resampler: _ChunkResampler | None = None
        output = self._synthesize(text)
        try:
            for rate, samples in output:
                arr = _to_float32_mono(samples)
                if not arr.size:
                    continue
                if resampler is None:
                    resampler = _ChunkResampler(int(rate), self.output_rate)
                elif resampler.input_rate != int(rate):
                    raise RuntimeError(f"Sample rate changed mid-stream: {resampler.input_rate} -> {rate}")
                pcm = _float_to_s16le(resampler.process(arr))
                if pcm:
                    yield pcm
            if resampler is not None:
                tail = _float_to_s16le(resampler.flush())
                if tail:
                    yield tail
        finally:
            if hasattr(output, "close"):
                output.close()


def create_server(engine: GenericPCMEngine, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Create a ``ThreadingHTTPServer`` bound to ``(host, port)`` serving ``/health`` and ``/tts``."""

    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.0 close-delimited streaming sends PCM chunks immediately without chunked framing.
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            LOG.info("%s - " + fmt, self.address_string(), *args)

        def _send_json(self, code: int, payload: dict[str, Any]):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?", 1)[0] != "/health":
                self._send_json(404, {"detail": "not found"})
                return
            self._send_json(
                200,
                {
                    "ready": True,
                    "busy": engine.lock.locked(),
                    "mode": engine.mode,
                    "sample_rate": engine.output_rate,
                    "channels": 1,
                    "format": "s16le",
                },
            )

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/tts":
                self._send_json(404, {"detail": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"detail": "invalid content-length"})
                return
            raw = self.rfile.read(max(0, length))
            content_type = (self.headers.get("Content-Type") or "").lower()
            if "application/json" in content_type:
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    text = str(payload.get("text", ""))
                except (ValueError, UnicodeDecodeError):
                    self._send_json(400, {"detail": "invalid json payload"})
                    return
            else:
                fields = parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
                text = (fields.get("text") or [""])[0]

            if not text.strip():
                self._send_json(400, {"detail": "text is required"})
                return

            if not engine.lock.acquire(blocking=False):
                self._send_json(409, {"detail": "model is busy; retry after the current request"})
                return

            iterator = None
            try:
                iterator = engine.stream(text)
                first = next(iterator, None)
                if not first:
                    raise RuntimeError("model returned no audio")
            except Exception:
                LOG.exception("TTS engine %s failed before first PCM chunk", engine.mode)
                try:
                    if iterator is not None and hasattr(iterator, "close"):
                        iterator.close()
                finally:
                    engine.lock.release()
                self._send_json(502, {"detail": "TTS inference failed; see service log"})
                return

            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Audio-Format", "s16le")
                self.send_header("X-Audio-Sample-Rate", str(engine.output_rate))
                self.send_header("X-Audio-Channels", "1")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(first)
                self.wfile.flush()
                for chunk in iterator:
                    if not chunk:
                        continue
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                LOG.info("Client disconnected mid-stream for %s", engine.mode)
            finally:
                try:
                    if hasattr(iterator, "close"):
                        iterator.close()
                finally:
                    engine.lock.release()

    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tts",
        required=True,
        choices=[*NEW_TTS_SLUGS, *NEW_TTS_CASES],
        help="Supplement TTS model slug (e.g. cosyvoice3) or Excel case number (11..19)",
    )
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="Port to bind (defaults to model's standard port 9891..9899)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--realtime", action="store_true", help="Use verified CosyVoice3 token graph and short fixed chunks")
    args = parser.parse_args(argv)

    root = args.local_root.resolve()
    spec = get_tts_spec(args.tts)
    reference = (args.reference or root / "test_assets/tts/reference_seed/reference.wav").resolve()
    transcript = (args.transcript or root / "test_assets/tts/reference_seed/transcript.txt").resolve()
    port = args.port or spec.default_port

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    LOG.info("Loading %s (%s) from %s", spec.name, spec.slug, root / spec.model_dir)
    synthesize, metadata = load_tts_engine(
        spec.case,
        root=root,
        reference=reference,
        transcript=transcript if spec.uses_transcript else None,
        threads=args.threads,
        seed=args.seed,
        realtime=args.realtime,
    )
    engine = GenericPCMEngine(spec.slug, synthesize, metadata)
    if not args.no_warmup:
        LOG.info("Warming up %s", spec.slug)
        total = sum(len(chunk) for chunk in engine.stream("你好，很高兴见到你。"))
        if total == 0:
            raise RuntimeError(f"Warm-up returned no PCM for {spec.slug}")
        LOG.info("Warm-up ok (%d PCM bytes)", total)

    server = create_server(engine, host=args.host, port=port)
    LOG.info("Serving %s on http://%s:%d/tts (health: /health)", spec.slug, args.host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
