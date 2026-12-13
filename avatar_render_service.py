"""Loopback protocol for a single, persistent segmented video renderer."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, perf_counter, sleep
import traceback
from urllib.request import urlopen
import wave


def wait_for_idle_renderer(url, model, portrait, *, idle_timeout=360):
    deadline = monotonic() + idle_timeout
    while True:
        try:
            with urlopen(url + "/health", timeout=5) as response:
                health = json.load(response)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not read {model} worker health at {url}: {exc}") from exc
        if health.get("model") != model or not health.get("ready"):
            raise RuntimeError(f"{url} is not a ready {model} worker")
        if Path(health.get("portrait", "")).resolve() != portrait:
            raise ValueError("LiveTalking and the video worker must use the same portrait")
        maximum = health.get("max_samples")
        if not isinstance(maximum, int) or maximum < 640:
            raise ValueError("Video worker did not report a usable segment limit")
        if not health.get("busy"):
            return health
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"{model} worker remained busy at {url} for {idle_timeout:g}s")
        sleep(min(1, remaining))


def create_renderer_server(port, model, portrait, max_seconds, render, *, renderer=None, settings=None):
    max_samples = max_seconds * 16000
    render_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_payload(self, content_type, payload, **headers):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                status = {"ready": True, "busy": render_lock.locked(), "model": model,
                          "portrait": str(portrait), "max_samples": max_samples}
                if renderer is not None:
                    status["renderer"] = renderer
                if settings is not None:
                    status["settings"] = settings
                self.send_payload("application/json", json.dumps(status).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/render":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 44 < size <= 2 * max_samples + 4096:
                self.send_error(400, f"Expected an audio/wav body of at most {max_seconds} seconds")
                return
            try:
                self.connection.settimeout(10)
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError("Incomplete WAV")
                with TemporaryDirectory() as folder:
                    audio = Path(folder) / "speech.wav"
                    audio.write_bytes(data)
                    try:
                        with wave.open(str(audio), "rb") as wav:
                            samples = wav.getnframes()
                            if ((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000)
                                    or not 0 < samples <= max_samples
                                    or len(wav.readframes(samples)) != 2 * samples):
                                raise ValueError("Invalid WAV contents")
                    except (wave.Error, EOFError, ValueError):
                        self.send_error(400, f"Expected 16 kHz PCM16 mono, up to {max_seconds} seconds")
                        return
                    if not render_lock.acquire(blocking=False):
                        self.send_error(409, f"{model} renderer is busy")
                        return
                    try:
                        start = perf_counter()
                        payload = render(audio, Path(folder)).read_bytes()
                        elapsed = perf_counter() - start
                    finally:
                        render_lock.release()
                if not payload:
                    raise ValueError("Renderer produced an empty MP4")
                print(f"{model}: {samples / 16000:.3f}s audio rendered in {elapsed:.3f}s", flush=True)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                traceback.print_exc()
                self.send_error(500, f"{model} segment generation failed")
                return
            try:
                self.send_payload("video/mp4", payload, **{"X-Render-Seconds": f"{elapsed:.6f}"})
            except OSError:
                pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve_renderer(port, model, portrait, max_seconds, render, *, renderer=None, settings=None):
    with create_renderer_server(port, model, portrait, max_seconds, render,
                                renderer=renderer, settings=settings) as server:
        print(f"{model} worker listening on 127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
