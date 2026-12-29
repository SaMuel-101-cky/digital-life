"""Sentence-buffered avatar shared by the local video workers."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from io import BytesIO
import os
import json
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic, perf_counter, sleep
from urllib.request import Request, urlopen
from uuid import uuid4
import wave

import cv2
import numpy as np

from avatars.base_avatar import AudioFrameData, BaseAvatar
from integrations.avatar.render_service import wait_for_idle_renderer
from registry import register
from utils.logger import logger
from integrations.liveportrait.timing import frame_indices

def load_model(opt):
    port = int(os.environ["AVATAR_WORKER_PORT"])
    url = f"http://127.0.0.1:{port}"
    portrait = Path(os.environ["AVATAR_WORKER_PORTRAIT"]).resolve()
    logger.info("Waiting for %s worker to be idle at %s", opt.model, url)
    health = wait_for_idle_renderer(url, opt.model, portrait)
    return url, health["max_samples"], health.get("settings", {})


def load_avatar(avatar_id):
    path = Path(os.environ["AVATAR_WORKER_PORTRAIT"])
    if os.environ["AVATAR_WORKER_MODEL"] in ("flashhead_lite", "flashhead_pro") and os.getenv("CIVAL_FLASHHEAD_IDLE_IMAGE"):
        path = Path(os.environ["CIVAL_FLASHHEAD_IDLE_IMAGE"])
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode portrait: {path}")
    height, width = image.shape[:2]
    model = os.environ["AVATAR_WORKER_MODEL"]
    if model in ("flashhead_lite", "flashhead_pro"):
        side = min(height, width)
        top = (height - side) // 2
        left = (width - side) // 2
        cropped = image[top : top + side, left : left + side]
        return cv2.resize(cropped, (512, 512), interpolation=cv2.INTER_AREA)
    scale = min(1, 512 / max(height, width))
    size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
    resized = cv2.resize(image, size)
    if model == "echomimic_v2":
        y, x = (512 - size[1]) // 2, (512 - size[0]) // 2
        return cv2.copyMakeBorder(resized, y, y, x, x, cv2.BORDER_CONSTANT)
    return resized


def warm_up(*_args, **_kwargs):
    """The separate worker loads the rendering pipeline."""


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
            logger.info("Segment worker render seconds: %s", response.headers.get("X-Render-Seconds", "unknown"))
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


def render_flash_slice(url, chunks, size):
    """Transfer a native FlashHead slice without an MP4 encode/decode round trip."""
    started = perf_counter()
    info = chunks[0].userdata
    samples = np.clip(np.concatenate([frame.data for frame in chunks]), -1, 1)
    request = Request(url + "/frames", data=(samples * 32767).astype("<i2").tobytes(), headers={
        "Content-Type": "application/octet-stream", "X-Stream-Id": info["_flash_stream"],
        "X-Stream-Sequence": str(info["_flash_sequence"]),
    })
    with urlopen(request, timeout=360) as response:
        width = int(response.headers["X-Frame-Width"])
        height = int(response.headers["X-Frame-Height"])
        count = int(response.headers["X-Frame-Count"])
        expected = width * height * 3 * count
        if (not 0 < width <= 2048 or not 0 < height <= 2048 or count != len(chunks) // 2
                or expected > 128 * 1024 * 1024):
            raise ValueError("Invalid FlashHead frame dimensions")
        payload = response.read(expected + 1)
    if len(payload) != expected:
        raise ValueError("Incomplete FlashHead frame response")
    rgb = np.frombuffer(payload, dtype=np.uint8).reshape(count, height, width, 3)
    frames = [cv2.resize(frame[:, :, ::-1], size) for frame in rgb]
    logger.info("FlashHead slice %s: %d frames, %.3fs request + conversion, worker %ss",
                info["_flash_sequence"], count, perf_counter() - started,
                response.headers.get("X-Render-Seconds", "unknown"))
    return frames


@register("avatar", "liveportrait")
@register("avatar", "echomimic_v2")
@register("avatar", "flashhead_lite")
@register("avatar", "flashhead_pro")
@register("avatar", "ditto")
class BufferedVideoAvatar(BaseAvatar):
    def __init__(self, opt, model, avatar):
        super().__init__(opt)
        self.worker_url, max_samples, *extra = model
        self.max_chunks = (max_samples // (2 * self.chunk)) * 2
        settings = extra[0] if extra else {}
        self.flash_streaming = (self.opt.model in ("flashhead_lite", "flashhead_pro")
                                and settings.get("frame_stream") == 1)
        if self.flash_streaming:
            self.max_chunks = min(self.max_chunks, 2 * int(settings["slice_len"]))
            self.flash_stream_id = uuid4().hex
            self.flash_sequence = 0
        self.frame_list_cycle = [avatar.copy()]
        self.size = (avatar.shape[1], avatar.shape[0])
        self.pending = Queue(maxsize=8)
        self.audio_lock = Lock()
        self.generation = 0
        self.chunks = []
        self.last_audio = 0
        self.wait_for_end = False
        self.silence = AudioFrameData(np.zeros(self.chunk, dtype=np.float32), type=1)
        source = os.getenv("FLASHHEAD_INHALE")
        if opt.model == "flashhead_lite" and source:
            from integrations.flashhead.inhale import attach
            self.interrupt_motion = attach(self, source)

    def put_msg_txt(self, msg, datainfo=None):
        info = datainfo or {}
        if not msg.strip() or not info.get("request_id") or not os.environ.get("CIVAL_E2E_RUN_DIR"):
            return super().put_msg_txt(msg, info)

        from eval.cival_e2e_events import record_stage

        segment = dict(info, tts_segment_id=uuid4().hex)
        super().put_msg_txt(msg, segment)
        now = perf_counter()
        record_stage("tts_segment_queued", segment.get("_cival_request_started_perf", now), now, segment)

    def queue_clip(self):
        if not self.chunks:
            return
        if len(self.chunks) % 2:
            self.chunks.append(self.silence)
        if getattr(self, "flash_streaming", False):
            first = self.chunks[0]
            self.chunks[0] = AudioFrameData(first.data, type=first.type, userdata=dict(
                first.userdata, _flash_stream=self.flash_stream_id, _flash_sequence=self.flash_sequence))
            self.flash_sequence += 1
        try:
            self.pending.put_nowait((self.generation, self.chunks))
        except Full:
            logger.warning("%s queue is full; dropping a speech segment", self.opt.model)
        self.chunks = []

    def put_audio_frame(self, audio_chunk, datainfo=None):
        info = dict(datainfo or {})
        if getattr(self, "flash_streaming", False):
            # Wait outside audio_lock so the playback loop can drain pending slices.
            generation = self.generation
            while self.pending.full():
                stop = getattr(self, "quit_event", None)
                if generation != self.generation or (stop and stop.is_set()):
                    return
                sleep(0.01)
            if generation != self.generation:
                return
        super().put_audio_frame(audio_chunk, info)
        data = np.zeros(self.chunk, dtype=np.float32)
        count = min(len(audio_chunk), self.chunk)
        data[:count] = audio_chunk[:count]
        with self.audio_lock:
            if info.get("status") == "start":
                self.queue_clip()
                self.wait_for_end = True
                if getattr(self, "flash_streaming", False) and (
                        not info.get("_flash_turn") or info["_flash_turn"] != getattr(self, "flash_turn", None)):
                    self.flash_turn = info.get("_flash_turn")
                    self.flash_stream_id = uuid4().hex
                    self.flash_sequence = 0
            self.chunks.append(AudioFrameData(data, userdata=info))
            self.last_audio = monotonic()
            finished = info.get("status") == "end"
            if finished:
                self.wait_for_end = False
            if finished or len(self.chunks) >= self.max_chunks:
                self.queue_clip()

    def flush_talk(self):
        super().flush_talk()
        with self.audio_lock:
            self.generation += 1
            self.flash_turn = None
            self.chunks = []
            if getattr(self, "flash_streaming", False):
                self.flash_stream_id = uuid4().hex
                self.flash_sequence = 0
            self.wait_for_end = False
            for queue in (self.pending, self.res_frame_queue):
                while True:
                    try:
                        queue.get_nowait()
                    except Empty:
                        break

    def paste_back_frame(self, pred_frame, idx):
        return pred_frame.copy()

    def render_with_buffer(self, quit_event):
        """Prepare slices sequentially ahead of the paced WebRTC output."""
        self.quit_event = quit_event
        self.init_customindex()
        self.tts.render(quit_event)
        processor = Thread(target=self.process_frames, args=(quit_event,))
        processor.start()
        ready = deque()
        playback = deque()
        idle = (None, (self.silence, self.silence))
        future = None
        future_gen = None
        future_audio = None
        generation = self.generation
        previous_turn = None
        idle_frames = 0
        underruns = 0
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                while not quit_event.is_set():
                    with self.audio_lock:
                        if generation != self.generation:
                            generation = self.generation
                            ready.clear()
                            playback.clear()
                            previous_turn = None
                            idle_frames = 0
                        if future is not None and future.done():
                            try:
                                frames = future.result()
                                if future_gen == generation and frames:
                                    ready.append((frames, future_audio))
                            except Exception:
                                logger.exception("FlashHead buffered slice failed")
                            future = None
                        # Keep only a bounded number of rendered slices in RAM.
                        if future is None and len(ready) < 4:
                            try:
                                future_gen, future_audio = self.pending.get_nowait()
                            except Empty:
                                pass
                            else:
                                if future_gen == generation:
                                    future = executor.submit(render_flash_slice, self.worker_url,
                                                             future_audio, self.size)
                        # Avoid queuing a full speech buffer of silence ahead of the first word.
                        # Keep the larger reserve whenever real frames are available.
                        target = 8 if playback or ready else 2
                        depth = self.output.get_buffer_size() + self.res_frame_queue.qsize()
                        if not self.res_frame_queue.full() and depth < target:
                            frame, audio = playback.popleft() if playback else idle
                            if frame is None:
                                if ready:
                                    frames, chunks = ready.popleft()
                                    turn = chunks[0].userdata.get("_flash_turn")
                                    if turn and turn == previous_turn and idle_frames:
                                        underruns += 1
                                        logger.warning("FlashHead intra-turn idle: %d frames", idle_frames)
                                    previous_turn, idle_frames = turn, 0
                                    playback.extend(zip(frames, zip(chunks[::2], chunks[1::2])))
                                    frame, audio = playback.popleft()
                                elif previous_turn:
                                    idle_frames += 1
                            self.res_frame_queue.put_nowait((frame, audio, 0))
                    quit_event.wait(0.005)
            finally:
                logger.info("FlashHead playback buffer underruns: %d", underruns)
                quit_event.set()
                processor.join()

    def render(self, quit_event):
        if (getattr(self, "flash_streaming", False) and self.opt.model == "flashhead_lite"
                and os.getenv("CIVAL_FLASH_PLAYBACK_BUFFER") == "1"):
            return self.render_with_buffer(quit_event)
        self.quit_event = quit_event
        self.init_customindex()
        self.tts.render(quit_event)
        processor = Thread(target=self.process_frames, args=(quit_event,))
        processor.start()
        executor = ThreadPoolExecutor(max_workers=1)
        prefetch = self.opt.model in ("echomimic_v2", "flashhead_lite", "flashhead_pro", "ditto")
        future = None
        clip_generation = None
        render_started = None
        playback_generation = None
        playback = iter(())
        idle_frame = (None, (self.silence, self.silence))
        try:
            while not quit_event.is_set():
                with self.audio_lock:
                    if (self.chunks and not self.wait_for_end and not self.pending.full()
                            and monotonic() - self.last_audio >= 0.35):
                        self.queue_clip()
                    if playback_generation != self.generation:
                        playback = iter(())
                    if not self.res_frame_queue.full() and self.output.get_buffer_size() < 8:
                        frame, audio = next(playback, idle_frame)
                        # The next result stays in its Future until the current
                        # clip is exhausted. Only one render can be ahead.
                        if frame is None and future is not None and future.done():
                            try:
                                frames = future.result()
                                if clip_generation == self.generation:
                                    request_id = next((str(data["request_id"]) for item in clip_audio
                                                       if (data := getattr(item, "userdata", None))
                                                       and data.get("request_id")), None)
                                    if request_id:
                                        self.send_msg(json.dumps({
                                            "event": "stage_latency", "stage": "video_segment",
                                            "seconds": perf_counter() - render_started,
                                            "request_id": request_id,
                                        }))
                                    playback_generation = clip_generation
                                    playback = iter(zip(frames, zip(clip_audio[::2], clip_audio[1::2])))
                                    frame, audio = next(playback, idle_frame)
                            except Exception:
                                logger.exception("%s worker could not render this segment", self.opt.model)
                            future = None
                        if future is None and (prefetch or frame is None):
                            try:
                                clip_generation, clip_audio = self.pending.get_nowait()
                            except Empty:
                                pass
                            else:
                                render_started = perf_counter()
                                renderer = render_flash_slice if getattr(self, "flash_streaming", False) else render_clip
                                future = executor.submit(renderer, self.worker_url, clip_audio, self.size)
                        self.res_frame_queue.put_nowait((frame, audio, 0))
                # WebRTC paces both tracks. Refill its bounded buffer without adding a
                # second frame clock that drifts on Windows.
                quit_event.wait(0.005)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            processor.join()
