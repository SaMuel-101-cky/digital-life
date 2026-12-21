import ast
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from queue import Queue
import tempfile
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen
import wave

class LaunchTests(unittest.TestCase):
    def test_combined_launcher_selects_current_cosyvoice(self):
        from integrations.liveportrait.launcher import launch_arguments
        argv = launch_arguments(Path("local/LiveTalking"), "cosyvoice", "http://127.0.0.1:9881", ["--listenport", "8012"])
        self.assertIn("cosyvoice", argv)
        self.assertIn("http://127.0.0.1:9881", argv)
        self.assertEqual(argv[-6:], ["--model", "liveportrait", "--fps", "25", "--max_session", "1"])

    def test_backend_runs_the_local_avatar_load_path(self):
        from integrations.liveportrait.launcher import add_backend
        source = """def main():
    _avatar_modules = {
        'musetalk': 'avatars.musetalk_avatar',
    }
    if opt.model == 'musetalk':
        model = 'muse'
    else:
        model = 'other'
    return model, global_avatars[opt.avatar_id], _avatar_modules['liveportrait']
"""
        from types import SimpleNamespace
        namespace = {"opt": SimpleNamespace(model="liveportrait", avatar_id="person"),
                     "global_avatars": {}, "load_model": lambda opt: "worker",
                     "load_avatar": lambda name: "portrait"}
        exec(compile(add_backend(source), "fixture", "exec"), namespace)
        self.assertEqual(namespace["main"](), ("worker", "portrait", "integrations.liveportrait.avatar"))

    def test_unknown_upstream_layout_is_rejected(self):
        from integrations.liveportrait.launcher import add_backend
        with self.assertRaises(RuntimeError):
            add_backend("def main(): pass")

    def test_eval_routes_liveportrait_with_cosyvoice(self):
        from eval.e2e.run_live_e2e_case import build_server_command
        command, _ = build_server_command(Path("resources"), "liveportrait", "person",
            "cosyvoice", "http://127.0.0.1:9881", 8014, "", "",
            portrait=Path("portrait.png"), worker_port=9873)
        self.assertEqual(command[2:4], ["-m", "integrations.liveportrait.launcher"])
        self.assertIn("--portrait", command)
        self.assertIn("portrait.png", command)
        self.assertIn("9873", command)
        self.assertIn("cosyvoice", command)

    def test_eval_routes_echomimic_to_the_segmented_worker(self):
        from eval.e2e.run_live_e2e_case import build_server_command
        command, _ = build_server_command(Path("resources"), "echomimic_v2", "person",
            "cosyvoice", "http://127.0.0.1:9881", 8014, "", "")
        self.assertEqual(command[2:4], ["-m", "integrations.liveportrait.launcher"])
        self.assertEqual(command[command.index("--model") + 1], "echomimic_v2")
        self.assertEqual(command[command.index("--worker-port") + 1], "9872")

    def test_worker_defaults_keep_resources_in_selected_local_root(self):
        from integrations.liveportrait.worker import resolve_paths
        root, portrait, config = resolve_paths(Path("resources"), None, None, None)
        self.assertTrue(root.as_posix().endswith("resources/local_models/repos/avatar_animation/FasterLivePortrait"))
        self.assertTrue(portrait.as_posix().endswith("resources/test_assets/video/portrait.png"))
        self.assertTrue(config.is_file())
        self.assertEqual(config.name, "onnx_infer_opset20.yaml")

    def test_worker_health_stays_available_while_rendering(self):
        from integrations.avatar.render_service import create_renderer_server, wait_for_idle_renderer

        audio = BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(1280))

        began = Event()
        finish = Event()
        portrait = Path("portrait.png").resolve()

        def render(_audio, folder):
            began.set()
            if not finish.wait(10):
                raise TimeoutError("test did not release render")
            result = folder / "video.mp4"
            result.write_bytes(b"video")
            return result

        with create_renderer_server(0, "liveportrait", portrait, 12, render, renderer="torch") as server:
            loop = Thread(target=server.serve_forever, daemon=True)
            loop.start()
            url = f"http://127.0.0.1:{server.server_port}"

            def send_render():
                with urlopen(url + "/render", data=audio.getvalue(), timeout=10) as response:
                    return response.read()

            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(send_render)
                    try:
                        self.assertTrue(began.wait(4))
                        with urlopen(url + "/health", timeout=2) as response:
                            health = json.load(response)
                        self.assertTrue(health["ready"])
                        self.assertTrue(health["busy"])
                        with self.assertRaises(HTTPError) as busy:
                            send_render()
                        self.assertEqual(busy.exception.code, 409)
                        with self.assertRaisesRegex(TimeoutError, "remained busy"):
                            wait_for_idle_renderer(url, "liveportrait", portrait, idle_timeout=0)
                        next_round = pool.submit(wait_for_idle_renderer, url, "liveportrait", portrait)
                    finally:
                        finish.set()
                    self.assertEqual(first.result(timeout=4), b"video")
                    ready = next_round.result(timeout=4)
                    self.assertEqual(ready["max_samples"], 192000)
                    self.assertEqual(ready["renderer"], "torch")
                    self.assertFalse(ready["busy"])
            finally:
                server.shutdown()
                loop.join()


class BufferedPlaybackTests(unittest.TestCase):
    def test_echomimic_prefetches_and_discards_prefetched_video_after_interrupt(self):
        from tests import test_cosyvoice  # Sets the local LiveTalking import path.
        from integrations.liveportrait.avatar import BufferedVideoAvatar
        from threading import Lock

        avatar = object.__new__(BufferedVideoAvatar)
        avatar.opt = SimpleNamespace(model="echomimic_v2")
        avatar.generation = 0
        avatar.chunks = []
        avatar.wait_for_end = False
        avatar.audio_lock = Lock()
        avatar.silence = "silent"
        avatar.pending = Queue()
        avatar.res_frame_queue = Queue(maxsize=1)
        avatar.worker_url = "local"
        avatar.size = (1, 1)
        avatar.output = SimpleNamespace(get_buffer_size=lambda: 0)
        avatar.tts = SimpleNamespace(render=lambda quit_event: None)
        avatar.init_customindex = lambda: None
        avatar.process_frames = lambda quit_event: None
        avatar.pending.put((0, ["first"] * 12))
        avatar.pending.put((0, ["old"] * 2))
        prefetched = Event()
        release = Event()
        stop = Event()

        def render(_url, audio, _size):
            if audio[0] == "old":
                prefetched.set()
                release.wait(5)
            return audio[::2]

        with patch("integrations.liveportrait.avatar.render_clip", render):
            loop = Thread(target=avatar.render, args=(stop,), daemon=True)
            loop.start()
            try:
                deadline = monotonic() + 4
                while True:
                    frame, _, _ = avatar.res_frame_queue.get(timeout=max(0, deadline - monotonic()))
                    if frame is not None:
                        break
                self.assertEqual(frame, "first")
                self.assertTrue(prefetched.wait(2), "next render did not start while first clip still had frames")
                avatar.flush_talk()
                avatar.pending.put((1, ["new"] * 2))
                release.set()
                deadline = monotonic() + 4
                while True:
                    frame, _, _ = avatar.res_frame_queue.get(timeout=max(0, deadline - monotonic()))
                    if frame is not None:
                        break
                self.assertEqual(frame, "new")
            finally:
                release.set()
                stop.set()
                loop.join(timeout=4)
