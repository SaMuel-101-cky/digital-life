import threading
import unittest
from fastapi.testclient import TestClient

class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "instruct2"
        self.output_rate = 16000
        self.model_rate = 24000
        self.failure = None
        self.payload = [b"\0" * 640]
    def stream(self, text):
        if self.failure:
            raise self.failure
        yield from self.payload

class ServiceTests(unittest.TestCase):
    def setUp(self):
        from integrations.cosyvoice.server import create_app
        self.engine = Engine()
        self.client = TestClient(create_app(self.engine))

    def test_health_and_pcm_contract(self):
        self.assertEqual(self.client.get("/health").json()["sample_rate"], 16000)
        response = self.client.post("/tts", data={"text": "你好"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"\0" * 640)
        self.assertEqual(response.headers["x-audio-format"], "s16le")
        self.assertFalse(self.engine.lock.locked())

    def test_blank_text_rejected(self):
        self.assertEqual(self.client.post("/tts", data={"text": "  "}).status_code, 400)

    def test_empty_and_failed_inference_are_errors_and_release_lock(self):
        self.engine.payload = []
        self.assertEqual(self.client.post("/tts", data={"text": "你好"}).status_code, 502)
        self.assertFalse(self.engine.lock.locked())
        self.engine.failure = RuntimeError("bad model")
        self.assertEqual(self.client.post("/tts", data={"text": "你好"}).status_code, 502)
        self.assertFalse(self.engine.lock.locked())

    def test_busy_model_fails_without_queuing(self):
        self.engine.lock.acquire()
        try:
            self.assertEqual(self.client.post("/tts", data={"text": "你好"}).status_code, 409)
        finally:
            self.engine.lock.release()

    def test_missing_local_weights_fail_before_loading(self):
        from integrations.cosyvoice.server import validate_resources
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                validate_resources(Path(directory), Path(directory), Path(directory))


    def test_stream_creation_failure_releases_model(self):
        def fail(text):
            raise RuntimeError("cannot construct stream")
        self.engine.stream = fail
        self.assertEqual(self.client.post("/tts", data={"text": "hi"}).status_code, 502)
        self.assertFalse(self.engine.lock.locked())

class ModelStreamTests(unittest.TestCase):
    def make_engine(self, completed):
        import numpy as np
        import torch
        from integrations.cosyvoice.server import Engine as ModelEngine
        class Model:
            sample_rate = 24000
            def inference_instruct2(self, text, instruction, wav, stream):
                for _ in range(4):
                    yield {"tts_speech": torch.full((1, 1200), 0.25)}
                completed.append(True)
        return ModelEngine(Model(), "local.wav", "instruct2", "", "instruction")

    def test_stateful_resampling_preserves_duration(self):
        import numpy as np
        engine = self.make_engine([])
        pcm = b"".join(engine.stream("hi"))
        samples = np.frombuffer(pcm, dtype="<i2")
        self.assertEqual(len(samples), 3200)
        self.assertTrue(np.all(np.abs(samples[100:-100] - 8191) < 10))

    def test_early_close_finishes_upstream_cleanup(self):
        completed = []
        iterator = self.make_engine(completed).stream("hi")
        next(iterator)
        iterator.close()
        self.assertEqual(completed, [True])

class DisconnectTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_releases_exclusive_model_access(self):
        import asyncio
        from integrations.cosyvoice.server import create_app
        engine = Engine()
        closed = []
        def stream(text):
            try:
                while True:
                    yield b"00"
            finally:
                closed.append(True)
        engine.stream = stream
        app = create_app(engine)
        disconnected = asyncio.Event()
        initial = [True]
        async def receive():
            if initial[0]:
                initial[0] = False
                return {"type": "http.request", "body": b"text=hi", "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}
        async def send(message):
            if message["type"] == "http.response.body":
                disconnected.set()
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/tts", "raw_path": b"/tts", "query_string": b"",
                 "headers": [(b"content-type", b"application/x-www-form-urlencoded")],
                 "client": ("127.0.0.1", 1), "server": ("localhost", 80), "root_path": ""}
        await asyncio.wait_for(app(scope, receive, send), 3)
        self.assertFalse(engine.lock.locked())
        self.assertEqual(closed, [True])

if __name__ == "__main__":
    unittest.main()
