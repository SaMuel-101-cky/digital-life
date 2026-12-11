"""Sentence-buffered FasterLivePortrait avatar for LiveTalking."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic
from urllib.request import Request, urlopen
import wave

import cv2
import numpy as np

from avatars.base_avatar import AudioFrameData, BaseAvatar
from registry import register
from utils.logger import logger
from liveportrait_timing import frame_indices

MAX_CHUNKS = 600


def load_model(opt):
    url = f"http://127.0.0.1:{int(os.environ['LIVEPORTRAIT_WORKER_PORT'])}"
    with urlopen(url + "/health", timeout=5):
        pass
    return url


def load_avatar(avatar_id):
    path = Path(os.environ["LIVEPORTRAIT_IMAGE"])
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode portrait: {path}")
    height, width = image.shape[:2]
    scale = min(1, 512 / max(height, width))
    size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
    return cv2.resize(image, size)


def warm_up(*_args, **_kwargs):
    """The separate worker prepares the portrait before exposing /health."""


def render_clip(url, chunks, size):
    wav = BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        samples = np.clip(np.concatenate([frame.data for frame in chunks]), -1, 1)
        stream.writeframes((samples * 32767).astype("<i2").tobytes())

    request = Request(url + "/render", data=wav.getvalue(), headers={"Content-Type": "audio/wav"})
    with TemporaryDirectory() as folder:
        path = Path(folder) / "render.mp4"
        with urlopen(request, timeout=360) as response:
            payload = response.read(32 * 1024 * 1024 + 1)
        if len(payload) > 32 * 1024 * 1024:
            raise ValueError("Rendered clip exceeded 32 MiB")
        path.write_bytes(payload)
        capture = cv2.VideoCapture(str(path))
        frames = []
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                frames.append(cv2.resize(image, size))
        finally:
            capture.release()
    return [frames[i] for i in frame_indices(len(frames), fps, len(chunks) // 2)]


@register("avatar", "liveportrait")
class LivePortraitAvatar(BaseAvatar):
    def __init__(self, opt, model, avatar):
        super().__init__(opt)
        self.worker_url = model
        self.frame_list_cycle = [avatar.copy()]
        self.size = (avatar.shape[1], avatar.shape[0])
        self.pending = Queue(maxsize=8)
        self.audio_lock = Lock()
        self.generation = 0
        self.chunks = []
        self.last_audio = 0
        self.silence = AudioFrameData(np.zeros(self.chunk, dtype=np.float32), type=1)

    def queue_clip(self):
        if not self.chunks:
            return
        if len(self.chunks) % 2:
            self.chunks.append(self.silence)
        try:
            self.pending.put_nowait((self.generation, self.chunks))
        except Full:
            logger.warning("LivePortrait queue is full; dropping a speech segment")
        self.chunks = []

    def put_audio_frame(self, audio_chunk, datainfo=None):
        info = dict(datainfo or {})
        if info.get("status") == "start" and info.get("_cival_request_started_perf") is not None and os.environ.get("CIVAL_E2E_RUN_DIR"):
            from time import perf_counter
            from eval.cival_e2e_events import record_stage
            record_stage("server_first_tts_audio_frame", info["_cival_request_started_perf"], perf_counter(), info)
        data = np.zeros(self.chunk, dtype=np.float32)
        count = min(len(audio_chunk), self.chunk)
        data[:count] = audio_chunk[:count]
        with self.audio_lock:
            if info.get("status") == "start":
                self.queue_clip()
            self.chunks.append(AudioFrameData(data, userdata=info))
            self.last_audio = monotonic()
            if info.get("status") == "end" or len(self.chunks) >= MAX_CHUNKS:
                self.queue_clip()

    def flush_talk(self):
        super().flush_talk()
        with self.audio_lock:
            self.generation += 1
            self.chunks = []
            for queue in (self.pending, self.res_frame_queue):
                while True:
                    try:
                        queue.get_nowait()
                    except Empty:
                        break

    def paste_back_frame(self, pred_frame, idx):
        return pred_frame.copy()

    def render(self, quit_event):
        self.quit_event = quit_event
        self.init_customindex()
        self.tts.render(quit_event)
        processor = Thread(target=self.process_frames, args=(quit_event,))
        processor.start()
        executor = ThreadPoolExecutor(max_workers=1)
        future = None
        clip_generation = None
        playback = iter(())
        try:
            while not quit_event.is_set():
                with self.audio_lock:
                    if self.chunks and monotonic() - self.last_audio >= 0.35:
                        self.queue_clip()
                    if clip_generation != self.generation:
                        playback = iter(())
                    if future is not None and future.done():
                        try:
                            frames = future.result()
                            if clip_generation == self.generation:
                                playback = iter(zip(frames, zip(clip_audio[::2], clip_audio[1::2])))
                        except Exception:
                            logger.exception("LivePortrait worker could not render this segment")
                        future = None
                    if not self.res_frame_queue.full() and self.output.get_buffer_size() < 8:
                        frame, audio = next(playback, (None, (self.silence, self.silence)))
                        if frame is None and future is None:
                            try:
                                clip_generation, clip_audio = self.pending.get_nowait()
                            except Empty:
                                pass
                            else:
                                future = executor.submit(
                                    render_clip, self.worker_url, clip_audio, self.size
                                )
                        self.res_frame_queue.put_nowait((frame, audio, 0))
                quit_event.wait(0.04)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            processor.join()
