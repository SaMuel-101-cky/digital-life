"""Paced playback independent of Whisper and MuseTalk inference."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread
from time import monotonic


def stride_for(seconds, batch, fps):
    # Leave a small margin for Whisper, compositing and WebRTC.
    return next((s for s in (1, 2, 3, 4, 6) if seconds <= 0.9 * batch * s / fps), 6)


def infer(avatar, window, index, packets, stop):
    import numpy as np
    import torch
    from realtime.muse import MuseBatches
    asr = avatar.asr
    batch = avatar.batch_size
    with torch.inference_mode():
        if stop.is_set() or packets[-1].expired():
            return
        if not hasattr(avatar, "_muse"):
            avatar._muse = MuseBatches(avatar)
        chunks = avatar._muse.encode(np.concatenate(window), len(packets), asr.stride_left_size)
        start = 0
        while start < len(packets):
            if packets[start].expired():
                start += 1
                continue
            size = min(batch, len(packets) - start)
            if start == 0 and packets[0].pair[0].userdata.get("status") == "start":
                size = min(2, size)
            stride = stride_for(getattr(avatar, "_frame_seconds", 0), 1, avatar.opt.fps)
            group = packets[start:start + size * stride]
            offset = start
            start += len(group)
            if stop.is_set() or group[-1].expired():
                continue
            positions = list(range(offset, start, stride))
            before = monotonic()
            predictions = avatar._muse.predict(chunks, positions, index)
            elapsed = monotonic() - before
            cost = elapsed / len(positions)
            if len(positions) == batch or not hasattr(avatar, "_frame_seconds"):
                avatar._frame_seconds = 0.5 * (getattr(avatar, "_frame_seconds", cost) + cost)
            avatar._inferred += len(positions)
            avatar._inference_seconds += elapsed
            for i, packet in enumerate(group):
                packet.prediction = predictions[i // stride]
                packet.reused = i % stride != 0


class Packet:
    def __init__(self, pair, index, stale):
        self.pair = pair
        self.index = index
        self.stale = stale
        self.prediction = None
        self.reused = False
        self.played = False

    def expired(self):
        return self.played or any(self.stale(f.userdata) for f in self.pair)


def schedule(avatar, output, stop, cursor, pool):
    import numpy as np
    from avatars.base_avatar import AudioFrameData

    asr = avatar.asr
    batch = avatar.batch_size
    left, right = asr.stride_left_size, asr.stride_right_size
    silence = np.zeros(avatar.chunk, dtype=np.float32)
    history = deque([silence] * left, maxlen=left)
    pending = deque()
    index = 0
    while not stop.is_set():
        if not pending:
            try:
                pending.append(asr.queue.get(timeout=0.1))
            except Empty:
                continue
            if output.empty():
                index = cursor[0]
                history.extend([silence] * left)
        # Amortize Whisper over already available PCM. Never wait for a full sentence.
        # Keep the Whisper window independent of the UNet micro-batch size.
        while len(pending) < 48 + right and pending[-1].userdata.get("status") != "end":
            try:
                item = asr.queue.get(timeout=0.008)
                pending.append(item)
                if item.userdata.get("status") == "end":
                    break
            except Empty:
                break
        if avatar.tts.stale(pending[0].userdata):
            pending = deque(f for f in pending if not avatar.tts.stale(f.userdata))
            history.extend([silence] * left)
            index = cursor[0]
            continue
        count = min(48, len(pending))
        frames = [pending.popleft() for _ in range(count)]
        samples = [f.data for f in frames]
        window = [*history, *samples, *(f.data for f in pending)]
        history.extend(samples)
        groups = (count + 2 * batch - 1) // (2 * batch)
        window.extend([silence] * (left + groups * 2 * batch + right - len(window)))
        if len(frames) % 2:
            frames.append(AudioFrameData(data=silence, type=1))
        packets = [Packet(frames[i:i+2], index + i//2, avatar.tts.stale)
                   for i in range(0, len(frames), 2)]
        future = pool.submit(infer, avatar, window, index, packets, stop)
        future.add_done_callback(report_error)
        for packet in packets:
            while not stop.is_set() and not packet.expired():
                try:
                    output.put((packet, packet.pair, packet.index), timeout=0.04)
                    break
                except Full:
                    pass
        index += len(packets)


def report_error(future):
    if not future.cancelled() and future.exception():
        logging.error("MuseTalk inference failed", exc_info=future.exception())


def take_current(output, stale):
    while True:
        try:
            packet = output.get_nowait()
        except Empty:
            return None
        if not any(stale(frame.userdata) for frame in packet[1]):
            return packet


class Playout:
    """Wait only at speech onset. Keep audio and its matching face together."""
    def __init__(self, limit_ms, fps):
        self.limit = limit_ms / 1000
        self.fps = fps
        self.reserve = min(self.limit, 0.32)
        self.last_reply = None
        self.idle = 0
        self.gaps = []

    def begin(self, now, estimate, reply):
        self.started = now
        self.earliest = now + min(0.36, max(0.12, estimate))
        self.by = now + 0.48
        self.resume = reply is not None and reply == self.last_reply

    def waiting(self, now, predicted, frames, complete):
        if self.limit and self.resume:
            return not predicted and now - self.started < 0.12
        if now < (self.earliest if predicted else self.by):
            return True
        if not self.limit or complete:
            return False
        # A 0.84s leading chunk needs more time than a 1.84s one. Let an
        # arriving second chunk release the hold early on faster machines.
        hold = self.limit if frames / self.fps < 1.2 else self.reserve
        return now - self.started < hold

    def observe(self, reply):
        if reply is None:
            if self.last_reply is not None:
                self.idle += 1
            return
        if self.idle and self.last_reply == reply:
            gap = self.idle / self.fps
            self.gaps.append(round(gap, 3))
            self.reserve = min(self.limit, self.reserve + gap)
        self.last_reply = reply
        self.idle = 0


def render(avatar, quit_event):
    import numpy as np
    from avatars.base_avatar import AudioFrameData
    from utils.image import mirror_index

    avatar.quit_event = quit_event
    avatar._realtime_pcm = True
    avatar._inferred = 0
    avatar._inference_seconds = 0.0
    avatar.init_customindex()
    avatar.tts.render(quit_event)
    gate = Playout(int(os.getenv("CHAT_BUFFER_MS", "0")), avatar.opt.fps)
    output = Queue(maxsize=50 if gate.limit else 10)
    cursor = [0]
    pool = ThreadPoolExecutor(max_workers=1)
    producer = Thread(target=schedule, args=(avatar, output, quit_event, cursor, pool))
    consumer = Thread(target=avatar.process_frames, args=(quit_event,))
    producer.start()
    consumer.start()
    silence = AudioFrameData(data=np.zeros(avatar.chunk, dtype=np.float32), type=1)
    deadline = monotonic()
    previous = None
    playing = False
    held = None
    missed = total = reused = 0
    try:
        while not quit_event.is_set():
            if not producer.is_alive() or not consumer.is_alive():
                logging.error("Real-time media thread stopped")
                break
            if avatar.output.get_buffer_size() >= 3 or avatar.res_frame_queue.full():
                quit_event.wait(0.005)
                continue
            if held is not None and held.expired():
                previous = held = None
                playing = False
            if held is None:
                item = take_current(output, avatar.tts.stale)
                held = item[0] if item else None
                if held and not playing:
                    gate.begin(monotonic(), getattr(avatar, "_frame_seconds", 0.06) * avatar.batch_size,
                               held.pair[0].userdata.get("_cival_request_started_perf"))
            waiting = False
            if held is not None and not playing:
                with output.mutex:
                    buffered = [held, *(item[0] for item in output.queue)]
                complete = any(f.userdata.get("status") == "end" for p in buffered for f in p.pair)
                waiting = gate.waiting(monotonic(), held.prediction is not None, len(buffered), complete)
            if held is None:
                previous = None
                playing = False
                frame, audio, index = None, [silence, silence], cursor[0]
            elif waiting:
                frame, audio, index = None, [silence, silence], held.index
            else:
                # Never insert silence between available PCM blocks for a late GPU batch.
                held.played = True
                playing = True
                frame, audio, index = held.prediction, held.pair, held.index
                total += 1
                if frame is None:
                    missed += 1
                    frame = previous
                else:
                    reused += int(held.reused)
                    previous = frame
                if frame is None:
                    frame = avatar.frame_list_cycle[mirror_index(avatar.get_avatar_length(), index)]
                    x1, y1, x2, y2 = avatar.coord_list_cycle[mirror_index(avatar.get_avatar_length(), index)]
                    frame = frame[y1:y2, x1:x2]
                held = None
            gate.observe(audio[0].userdata.get("_cival_request_started_perf"))
            avatar.res_frame_queue.put_nowait((frame, audio, mirror_index(avatar.get_avatar_length(), index)))
            cursor[0] = index + 1
            deadline = max(deadline + 1 / avatar.opt.fps, monotonic())
            quit_event.wait(max(0, deadline - monotonic()))
    finally:
        quit_event.set()
        producer.join()
        pool.shutdown(wait=True, cancel_futures=True)
        stats = dict(session_id=avatar.sessionid, speech_frames=total,
                     audio_gaps_s=gate.gaps, audio_gap_total_s=round(sum(gate.gaps), 3),
                     inferred_frames=avatar._inferred, unet_vae_seconds=round(avatar._inference_seconds, 4),
                     late_frames=missed, reused_frames=reused, fresh_frames=total-missed-reused)
        logging.getLogger("utils.logger").info("Mouth playback %s", stats)
        if os.getenv("CIVAL_E2E_RUN_DIR"):
            path = Path(os.environ["CIVAL_E2E_RUN_DIR"]) / "mouth_playback.jsonl"
            with path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(stats) + "\n")
        consumer.join()
