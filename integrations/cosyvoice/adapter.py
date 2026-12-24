"""LiveTalking TTS plugin for the repository's mono 16 kHz PCM service."""
import logging
import json
import os
from http.client import HTTPException
from threading import Event
from time import perf_counter
from uuid import uuid4
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
from tts.base_tts import BaseTTS, State
from registry import register

LOG = logging.getLogger(__name__)


def open_when_available(request, cancel, budget=10.0):
    """Retry only explicit pre-stream lock conflicts, never a partial stream."""
    deadline = perf_counter() + budget
    delay = 0.1
    while not cancel.is_set():
        try:
            return urlopen(request, timeout=60)
        except HTTPError as exc:
            exc.close()
            if exc.code != 409:
                raise
            remaining = deadline - perf_counter()
            if remaining <= delay:
                raise
            LOG.info("CosyVoice busy (409), retry in %.2fs", delay)
            if cancel.wait(delay):
                return None
            delay = min(delay * 2, 0.5)


def pcm_frames(response, frame_samples, running):
    """Reassemble HTTP reads independently of sample/frame boundaries."""
    if frame_samples < 1:
        raise ValueError("frame_samples must be positive")
    size = frame_samples * 2
    pending = bytearray()
    while running():
        chunk = response.read(size - len(pending))
        if not running():
            return
        if not chunk:
            break
        pending.extend(chunk)
        if len(pending) == size:
            yield np.frombuffer(pending, dtype="<i2").astype(np.float32) / 32768.0
            pending.clear()
    if not running():
        return
    if len(pending) % 2:
        raise ValueError("Truncated PCM16 sample")
    if pending:
        pending.extend(b"\0" * (size - len(pending)))
        yield np.frombuffer(pending, dtype="<i2").astype(np.float32) / 32768.0


@register("tts", "cosyvoice")
class CosyVoiceTTS(BaseTTS):
    def __init__(self, opt, parent):
        super().__init__(opt, parent)
        self._cancel = Event()
        self.interrupted_at = 0.0

    def put_msg_txt(self, msg, datainfo=None):
        info = datainfo or {}
        # Worker-backed avatars assign and log their own segment ID. Replacing
        # it here would leave the client waiting for a second, unplayed ID.
        if info.get("tts_segment_id"):
            return super().put_msg_txt(msg, info)
        if not msg.strip() or not info.get("request_id") or not os.environ.get("CIVAL_E2E_RUN_DIR"):
            return super().put_msg_txt(msg, info)
        from eval.cival_e2e_events import record_stage

        segment = dict(info, tts_segment_id=uuid4().hex)
        now = perf_counter()
        record_stage("tts_segment_queued", segment.get("_cival_request_started_perf", now), now, segment)
        return super().put_msg_txt(msg, segment)

    def stale(self, metadata):
        return (metadata or {}).get("_cival_request_started_perf", float("inf")) < self.interrupted_at

    def flush_talk(self):
        self.interrupted_at = perf_counter()
        self._cancel.set()
        super().flush_talk()

    def stop_tts(self):
        self._cancel.set()

    def txt_to_audio(self, msg):
        text, metadata = msg
        if not text.strip() or self.state != State.RUNNING or self.stale(metadata):
            return
        cancel = self._cancel = Event()
        running = lambda: self.state == State.RUNNING and not cancel.is_set() and not self.stale(metadata)
        form = {"text": text}
        reference = getattr(self.parent, "experiment_reference", None)
        if reference:
            form.update(reference_wav=reference[0], reference_text=reference[1])
        request = Request(
            self.opt.TTS_SERVER.rstrip("/") + "/tts",
            data=urlencode(form).encode("ascii"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        started = perf_counter()
        sent = False
        failed = False
        try:
            response = open_when_available(request, cancel, budget=float(os.getenv("CIVAL_TTS_BUSY_RETRY_S", "10")))
            if response is None:
                return
            with response:
                for frame in pcm_frames(response, self.chunk, running):
                    if getattr(self.parent, "_realtime_pcm", False) is True:
                        # 50 x 20 ms. Pause the HTTP reader while playback catches up.
                        while running() and self.parent.asr.queue.qsize() >= 50:
                            if self.parent.quit_event.is_set() or cancel.wait(0.02):
                                return
                    if not running():
                        return
                    event = dict(metadata)
                    if not sent:
                        observed = perf_counter()
                        notify = getattr(self.parent, "send_msg", None)
                        if notify and metadata.get("request_id"):
                            notify(json.dumps({
                                "event": "stage_latency", "stage": "tts_first_pcm",
                                "seconds": observed - started,
                                "request_id": metadata["request_id"],
                            }))
                        if os.environ.get("CIVAL_E2E_RUN_DIR"):
                            from eval.cival_e2e_events import record_stage
                            record_stage("tts_first_pcm", started, observed, metadata)
                        event.update(status="start", text=text)
                        LOG.info("CosyVoice first PCM: %.1f ms", (perf_counter() - started) * 1000)
                    self.parent.put_audio_frame(frame, event)
                    sent = True
        except (OSError, ValueError, HTTPException) as exc:
            failed = True
            LOG.warning("CosyVoice request failed: %s", exc)
        finally:
            if sent and running():
                event = dict(metadata, status="end", text=text)
                if failed:
                    event["error"] = "cosyvoice_request_failed"
                self.parent.put_audio_frame(np.zeros(self.chunk, dtype=np.float32), event)
