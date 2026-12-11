import logging
from time import perf_counter
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from .base_tts import BaseTTS, State
from .edge import register

logger = logging.getLogger(__name__)
FRAME_BYTES = 640


@register("tts", "cosyvoice")
class CosyVoiceTTS(BaseTTS):
    def txt_to_audio(self, msg):
        text, metadata = msg
        endpoint = self.opt.TTS_SERVER.rstrip("/") + "/tts"
        request = Request(endpoint, data=urlencode({"text": text}).encode("ascii"))
        started = perf_counter()
        first = True

        try:
            with urlopen(request, timeout=60) as response:
                while self.state == State.RUNNING:
                    pcm = response.read(FRAME_BYTES)
                    if self.state != State.RUNNING:
                        return
                    if not pcm:
                        break
                    if len(pcm) % 2:
                        raise ValueError("CosyVoice returned an incomplete PCM sample")

                    if first:
                        from cival_e2e_events import record_stage
                        record_stage("tts_first_pcm", started, perf_counter(), metadata)
                    frame = np.frombuffer(pcm.ljust(FRAME_BYTES, b"\0"), dtype="<i2")
                    frame = frame.astype(np.float32) / 32768.0
                    event = dict(metadata)
                    if first:
                        event.update(status="start", text=text)
                    self.parent.put_audio_frame(frame, event)
                    if first:
                        print(f"CosyVoice first_frame_queued_ms={(perf_counter() - started) * 1000:.1f}", flush=True)
                        first = False

                if not first and self.state == State.RUNNING:
                    event = dict(metadata)
                    event.update(status="end", text=text)
                    self.parent.put_audio_frame(np.zeros(320, dtype=np.float32), event)
        except (OSError, ValueError):
            logger.exception("CosyVoice streaming request failed")