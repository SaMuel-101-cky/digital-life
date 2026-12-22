"""Measured WebRTC chat client for a single LiveTalking E2E case."""
import argparse
import asyncio
import json
import os
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .e2e_suite import E2E_CASES
else:
    from e2e_suite import E2E_CASES

def measurement_status(metrics, failures, observed, planned, minimum):
    return "completed" if metrics and len(metrics) >= minimum and not failures and observed >= planned - 0.1 else "failed"



PROMPT = "请只用一句自然的普通话说：你好，欢迎回来。我们在家做一次深呼吸，轻轻活动肩膀，慢慢放松下来。"


def media_coverage_ok(video_times, last_audio_time, started, duration):
    end = started + duration
    return bool(len(video_times) >= 2 and last_audio_time is not None
                and video_times[-1] >= end - 2.0 and last_audio_time >= end - 2.0)

class Capture:
    def __init__(self, out: Path):
        global aiohttp, cv2, np, AudioResampler, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        import aiohttp
        import cv2
        import numpy as np
        from av import AudioResampler
        from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        self.closing = False
        self.last_audio_time = None
        self.mode = "chat"
        self.skip_interruption = False
        self.single_request = False
        self.track_tts_segments = False
        self.reply_timeout = 60
        self.metrics, self.interruptions, self.failures = [], [], []
        self.duration_observed_s = 0
        self.session_id = None
        self.out = out
        self.emotion = None
        self.emotions = {}
        self.loop = asyncio.get_running_loop()
        self.video_times = []
        self.audio_observations = []
        self.video_events = {}
        self.audio_first = {}
        self.audio_events = {}
        self.audio_last_loud = {}
        self.loud_audio_times = []
        self.llm_complete = set()
        self.events = []
        self.tasks = []
        self.writer = None
        self.audio_file = wave.open(str(out / "client_audio.wav"), "wb")
        self.audio_file.setnchannels(1)
        self.audio_file.setsampwidth(2)
        # aiortc Opus is clocked at 48 kHz; set a valid WAV header even when a
        # failed request produces no decoded audio frames.
        self.audio_file.setframerate(48000)
        self.audio_rate = None
        self.audio_resampler = AudioResampler(format="s16", layout="mono", rate=48000)
        self.audio_input_format = None
        self.audio_input_layout = None
        self.audio_input_channels = None
        self.audio_output_samples = 0
        self.audio_near_clip_samples = 0
        self.audio_nonzero_samples = 0
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pc.addTransceiver("audio", direction="recvonly")
        self.pc.addTransceiver("video", direction="recvonly")
        self.channel = self.pc.createDataChannel("events")
        self.channel_ready = asyncio.Event()
        self.track_ready = {"audio": asyncio.Event(), "video": asyncio.Event()}

        @self.channel.on("open")
        def on_channel_open():
            self.channel_ready.set()

        @self.channel.on("message")
        def on_message(message):
            now = self.loop.time()
            try:
                item = json.loads(message)
            except (TypeError, json.JSONDecodeError):
                return
            item["client_elapsed_s"] = round(now - self.started, 6) if hasattr(self, "started") else None
            item["client_utc"] = datetime.now(timezone.utc).isoformat()
            self.events.append(item)
            self._write_event(item)
            rid = item.get("request_id")
            if not rid:
                return
            if item.get("status") == "cival_reply_video_frame":
                self.video_events.setdefault(rid, []).append(now)
            if item.get("status") in ("start", "end"):
                self.audio_events.setdefault(rid, []).append({
                    "status": item["status"], "time": now,
                    "tts_segment_id": item.get("tts_segment_id"), "error": item.get("error"),
                })
                if item.get("status") == "start":
                    prior = [t for t in self.loud_audio_times if now - 0.1 <= t <= now + 0.1]
                    if prior:
                        self.audio_first.setdefault(rid, min(prior))

        @self.pc.on("track")
        def on_track(track):
            self.tasks.append(asyncio.create_task(self._receive(track)))

    def _write_event(self, item):
        with (self.out / "client_events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _write_activity(self, rid=None, active=False):
        state = {
            "case_id": getattr(self, "case_id", None),
            "session_id": getattr(self, "session_id", None),
            "request_id": rid,
            "active": active,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.out / "active_request.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

    def _write_audio_frame(self, frame, now):
        self.last_audio_time = now
        pcm = frame.to_ndarray().reshape(-1)
        if pcm.dtype != np.int16:
            raise TypeError(f"Expected resampled s16 PCM, got {pcm.dtype}")
        rate = int(frame.sample_rate or 48000)
        if self.audio_rate is None:
            self.audio_rate = rate
            self.audio_file.setframerate(rate)
        self.audio_file.writeframes(pcm.astype("<i2", copy=False).tobytes())
        self.audio_output_samples += int(pcm.size)
        pcm32 = pcm.astype(np.int32, copy=False)
        self.audio_near_clip_samples += int(np.count_nonzero(np.abs(pcm32) >= 32760))
        self.audio_nonzero_samples += int(np.count_nonzero(pcm32))

        rms = float(np.sqrt(np.mean(np.square(pcm32.astype(np.float64))))) if pcm.size else 0.0
        if rms >= 262:
            self.loud_audio_times.append(now)
            active = []
            for rid, markers in self.audio_events.items():
                past = [x for x in markers if x["time"] <= now]
                if past and past[-1]["status"] == "start":
                    active.append(rid)
            for rid in active:
                self.audio_first.setdefault(rid, now)
                self.audio_last_loud[rid] = now
            self.audio_observations.append({
                "elapsed_s": round(now - self.started, 6) if hasattr(self, "started") else None,
                "rms": round(rms, 3),
                "request_ids": ",".join(active),
            })

    async def _receive(self, track):
        try:
            while True:
                frame = await track.recv()
                now = self.loop.time()
                self.track_ready[track.kind].set()
                if track.kind == "video":
                    self.video_times.append(now)
                    image = frame.to_ndarray(format="bgr24")
                    if self.writer is None:
                        h, w = image.shape[:2]
                        self.writer = cv2.VideoWriter(
                            str(self.out / "client_video.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h)
                        )
                    self.writer.write(image)
                else:
                    if self.audio_input_format is None:
                        self.audio_input_format = frame.format.name
                        self.audio_input_layout = frame.layout.name
                        self.audio_input_channels = len(frame.layout.channels)
                    for mono_frame in self.audio_resampler.resample(frame):
                        self._write_audio_frame(mono_frame, now)

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self.closing:
                self.failures.append({"event": "receive_track_failed", "track": track.kind, "error": str(exc)})

    async def wait_media(self, timeout):
        try:
            await asyncio.wait_for(asyncio.gather(*(e.wait() for e in self.track_ready.values())), timeout)
        except asyncio.TimeoutError as exc:
            missing = [k for k, e in self.track_ready.items() if not e.is_set()]
            raise asyncio.TimeoutError(f"First media timeout after {timeout}s: {missing}") from exc

    async def connect(self, base_url: str, avatar: str, tts: str):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            await self.pc.setLocalDescription(await self.pc.createOffer())
            offer_data = {
                "sdp": self.pc.localDescription.sdp,
                "type": self.pc.localDescription.type,
                "avatar": avatar,
                "tts": "cosyvoice" if tts == "openvoice" else tts,
            }
            async with session.post(base_url + "/offer", json=offer_data) as response:
                response.raise_for_status()
                answer = await response.json()
            await self.pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
            self.session_id = str(answer["sessionid"])
            try:
                await asyncio.wait_for(self.channel_ready.wait(), 30)
            except asyncio.TimeoutError as exc:
                raise asyncio.TimeoutError("WebRTC events channel did not open in 30s") from exc
            await self.wait_media(float(os.environ.get("CIVAL_MEDIA_TIMEOUT_S", "90")))
        self._write_activity()

    async def start_emotion(self):
        command = os.getenv("CIVAL_EMOTION_COMMAND")
        if not command or self.mode != "chat":
            return
        self.emotion = await asyncio.create_subprocess_exec(
            *json.loads(command), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8"))
        ready = await asyncio.wait_for(self.emotion.stdout.readline(), 240)
        if ready.strip() != b"ready":
            raise RuntimeError("Emotion worker startup failed, see client.log")

    async def post_chat(self, base_url, session, rid, interrupt=False, text_override=None):
        text = text_override if text_override is not None else ((os.getenv("CIVAL_INTERRUPT_TEXT") or PROMPT) if interrupt else PROMPT)
        if self.emotion:
            if interrupt:
                async with session.post(base_url + "/interrupt_talk", json={"sessionid":self.session_id}) as res:
                    res.raise_for_status()
                    if (await res.json()).get("code") != 0:
                        raise RuntimeError("Interrupt rejected")
            self.emotion.stdin.write(b"go\n")
            await self.emotion.stdin.drain()
            line = await asyncio.wait_for(self.emotion.stdout.readline(), 30)
            if not line:
                raise RuntimeError("Emotion inference failed, see client.log")
            item = json.loads(line)
            self.emotions[rid] = item
            text = f"用户语音情绪参考：{item['label']}。请结合情绪自然回复，不要复述标签。\n{text}"
        payload = {
            "sessionid": self.session_id,
            "type": self.mode,
            "text": text,
            "request_id": rid,
            "case_id": self.case_id,
            "interrupt": interrupt,
        }
        async with session.post(base_url + "/human", json=payload) as response:
            response.raise_for_status()
            result = await response.json()
        if result.get("code") != 0:
            raise RuntimeError("LiveTalking rejected the measured chat request")

    async def wait_service_event(self, event_path: Path, rid: str, event: str, deadline: float):
        while self.loop.time() < deadline:
            if event_path.exists():
                try:
                    lines = event_path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    lines = []
                for line in lines:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("request_id") == rid and item.get("event") == event:
                        return item
                    if event == "llm_response_complete" and item.get("request_id") == rid and item.get("event") == "llm_response_error":
                        return item
            await asyncio.sleep(0.2)
        return None

    def summarize_request(self, rid, sent, response, interrupted=False):
        v_events = self.video_events.get(rid, [])
        first_video_event = min(v_events) if v_events else None
        first_video = next((t for t in self.video_times if first_video_event is not None and t >= first_video_event), None)
        aud = self.audio_first.get(rid)
        fps = None
        if len(v_events) >= 2:
            start = first_video if first_video is not None else min(v_events)
            end = next((t for t in reversed(self.video_times) if t >= max(v_events)), None)
            if end is not None and end > start:
                n = sum(start <= t <= end for t in self.video_times)
                fps = round((n - 1) / (end - start), 3)
        service = response or {}
        llm_completed = service.get("event") == "llm_response_complete"
        return {
            "request_id": rid,
            "client_send_elapsed_s": round(sent - self.started, 6),
            "llm_first_text_s": self._service_ms(rid, "llm_first_text"),
            "tts_first_server_audio_s": self._service_ms(rid, "server_first_tts_audio_frame"),
            "client_first_non_silent_audio_s": round(aud - sent, 6) if aud else None,
            "client_first_reply_video_frame_s": round(first_video - sent, 6) if first_video else None,
            "client_reply_fps": fps,
            "llm_response_complete_s": service.get("elapsed_ms", None) / 1000 if llm_completed and service.get("elapsed_ms") is not None else None,
            "interruption_recovery": interrupted,
        }

    def finalize_metrics(self, metrics):
        for metric in metrics:
            metric.update(self.summarize_request(
                metric["request_id"], self.started + metric["client_send_elapsed_s"], None,
                metric.get("interruption_recovery", False)))
            rid = metric["request_id"]
            metric["llm_response_complete_s"] = self._service_ms(rid, "llm_response_complete")
            metric["emotion_s"] = getattr(self, "emotions", {}).get(rid, {}).get("inference_s")
            video = metric["server_video_s"] = self._service_ms(rid, "server_first_reply_video_frame_queued")
            audio = metric.get("tts_first_server_audio_s")
            metric["video_after_audio_s"] = video - audio if video is not None and audio is not None else None
        return metrics

    def _service_ms(self, rid, event):
        path = getattr(self, "event_path", self.out / "service_events.jsonl")
        if not path.exists():
            return None
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("request_id") == rid and item.get("event") == event:
                return item.get("elapsed_ms", 0) / 1000
        return None

    def _first_received_video_for(self, rid):
        markers = self.video_events.get(rid, [])
        if not markers:
            return None
        marker = min(markers)
        return next((t for t in self.video_times if t >= marker), None)

    async def _wait_reply(self, event_path: Path, rid: str, sent: float, end_at: float):
        deadline = min(end_at, sent + self.reply_timeout)
        response = None
        while self.loop.time() < deadline:
            if self.mode == "chat" and event_path.exists():
                for line in event_path.read_text(encoding="utf-8").splitlines():
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("request_id") == rid and item.get("event") in ("llm_response_complete", "llm_response_error"):
                        response = item
                if response and response["event"] == "llm_response_error":
                    return response
            if rid in self.audio_first and self._first_received_video_for(rid) is not None:
                return response
            await asyncio.sleep(0.05)
        return response

    def _expected_reply_segments(self, rid):
        path = getattr(self, "event_path", self.out / "service_events.jsonl")
        segments = set()
        # Echo queues its only text item before the HTTP response. Chat can
        # keep queuing more text until its LLM stream completes.
        finished = self.mode == "echo"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("request_id") != rid:
                    continue
                if item.get("event") == "tts_segment_queued" and item.get("tts_segment_id"):
                    segments.add(item["tts_segment_id"])
                elif item.get("event") == "llm_response_complete":
                    finished = True
        return segments if finished and segments else None

    async def _wait_audio_idle(self, rid: str, deadline: float, quiet_s: float = 0.8):
        expected = None
        while self.loop.time() < deadline:
            if self.track_tts_segments and expected is None:
                expected = self._expected_reply_segments(rid)
            markers = self.audio_events.get(rid, [])
            last_loud = self.audio_last_loud.get(rid)
            if markers and markers[-1]["status"] == "end":
                last_marker = markers[-1]["time"]
                if self.loop.time() - last_marker >= quiet_s and (last_loud is None or self.loop.time() - last_loud >= quiet_s):
                    if not self.track_tts_segments:
                        return True
                    ended = {marker.get("tts_segment_id") for marker in markers
                             if marker["status"] == "end" and not marker.get("error")}
                    if expected and expected <= ended:
                        return True
            await asyncio.sleep(0.05)
        return False

    def _first_media_failure(self, rid, sent, end_at):
        event = "first_reply_media_timeout"
        if self.track_tts_segments and self.skip_interruption and end_at < sent + self.reply_timeout:
            event = "measurement_window_ended_before_first_reply"
        return {"request_id": rid, "event": event}

    async def run(self, base_url: str, event_path: Path, duration: int, case_id: str):
        self.event_path = event_path
        self.case_id = case_id
        self.started = self.loop.time()
        end_at = self.started + duration
        metrics = []
        interruptions = []
        failures = self.failures
        request_no = 0
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
            # First turn: wait for real received media, then interrupt while it is playing.
            if self.loop.time() < end_at:
                request_no += 1
                rid = str(uuid.uuid4())
                sent = self.loop.time()
                self._write_activity(rid, True)
                await self.post_chat(base_url, session, rid)
                response = await self._wait_reply(event_path, rid, sent, end_at)
                metrics.append(self.summarize_request(rid, sent, response))
                self._write_activity(rid, False)
                if response and response.get("event") == "llm_response_error":
                    failures.append({"request_id": rid, "event": "llm_response_error"})
                elif rid not in self.audio_first or self._first_received_video_for(rid) is None:
                    failures.append(self._first_media_failure(rid, sent, end_at))
                elif not self.skip_interruption and self.loop.time() + 1.0 < end_at:
                    await asyncio.sleep(1.0)
                    markers = self.audio_events.get(rid, [])
                    still_playing = markers and markers[-1]["status"] == "start"
                    if not still_playing:
                        failures.append({"request_id": rid, "event": "interruption_not_exercised_output_already_ended"})
                    interrupted_at = self.loop.time()
                    recovery_id = str(uuid.uuid4())
                    self._write_activity(recovery_id, True)
                    await self.post_chat(base_url, session, recovery_id, interrupt=True)
                    recovery_complete = await self._wait_reply(event_path, recovery_id, interrupted_at, end_at)
                    recovery_metrics = self.summarize_request(recovery_id, interrupted_at, recovery_complete, True)
                    recovery_audio = self.audio_first.get(recovery_id)
                    recovery_video = self._first_received_video_for(recovery_id)
                    recovery_metrics["interrupt_to_first_audio_s"] = round(recovery_audio - interrupted_at, 6) if recovery_audio is not None else None
                    recovery_metrics["interrupt_to_first_video_frame_s"] = round(recovery_video - interrupted_at, 6) if recovery_video is not None else None
                    candidates = [x for x in (recovery_audio, recovery_video) if x is not None]
                    recovery_metrics["interrupt_to_first_valid_media_s"] = round(min(candidates) - interrupted_at, 6) if candidates else None
                    interruptions.append(recovery_metrics)
                    metrics.append(recovery_metrics)
                    self._write_activity(recovery_id, False)
                    if recovery_complete and recovery_complete.get("event") == "llm_response_error":
                        failures.append({"request_id": recovery_id, "event": "llm_response_error"})
                    elif recovery_audio is None or recovery_video is None:
                        failures.append({"request_id": recovery_id, "event": "interruption_recovery_media_timeout"})
                    else:
                        if not await self._wait_audio_idle(recovery_id, min(end_at, self.loop.time() + 30)):
                            failures.append({"request_id": recovery_id, "event": "recovery_audio_not_finished"})

                if self.skip_interruption and not failures:
                    if not await self._wait_audio_idle(rid, end_at):
                        failures.append({"request_id": rid, "event": "reply_audio_not_finished"})
                    elif self.track_tts_segments:
                        metrics[-1]["reply_playback_complete_s"] = round(self.loop.time() - sent, 6)
                # Keep one request active at a time so spoken outputs cannot overlap in the harness.
                while not self.single_request and self.loop.time() < end_at and not failures:
                    if end_at - self.loop.time() < 20:
                        break
                    request_no += 1
                    next_id = str(uuid.uuid4())
                    next_sent = self.loop.time()
                    self._write_activity(next_id, True)
                    await self.post_chat(base_url, session, next_id)
                    next_response = await self._wait_reply(event_path, next_id, next_sent, end_at)
                    next_metrics = self.summarize_request(next_id, next_sent, next_response)
                    metrics.append(next_metrics)
                    self._write_activity(next_id, False)
                    if next_response and next_response.get("event") == "llm_response_error":
                        failures.append({"request_id": next_id, "event": "llm_response_error"})
                        break
                    if next_id not in self.audio_first or self._first_received_video_for(next_id) is None:
                        failures.append(self._first_media_failure(next_id, next_sent, end_at))
                        break
                    idle = await self._wait_audio_idle(next_id, end_at)
                    if not idle:
                        failures.append({"request_id": next_id, "event": "reply_audio_not_finished"})
                        break
                    if self.track_tts_segments:
                        next_metrics["reply_playback_complete_s"] = round(self.loop.time() - next_sent, 6)

        if not failures and self.loop.time() < end_at:
            await asyncio.sleep(end_at - self.loop.time())
        if self.mode == "chat":
            for metric in metrics:
                rid = metric["request_id"]
                metric["llm_response_complete_s"] = self._service_ms(rid, "llm_response_complete")
                if metric["llm_response_complete_s"] is None:
                    failures.append({"request_id": rid, "event": "llm_completion_not_observed"})
        if not media_coverage_ok(self.video_times, self.last_audio_time, self.started, duration):
            failures.append({"event": "media_did_not_cover_measurement_window"})
        self.metrics = self.finalize_metrics(metrics)
        if self.mode == "chat":
            for item in self.metrics:
                if item["llm_first_text_s"] is None:
                    failures.append({"request_id":item["request_id"],"event":"llm_first_text_missing"})
        if not self.skip_interruption and not interruptions:
            failures.append({"event":"interruption_not_exercised"})
        self.interruptions = interruptions
        self.failures = failures
        self.duration_observed_s = round(self.loop.time() - self.started, 3)
        self._write_activity(None, False)

    async def close(self):
        if self.emotion and self.emotion.returncode is None:
            self.emotion.terminate()
            await self.emotion.wait()
        self.closing = True
        await self.pc.close()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for mono_frame in self.audio_resampler.resample(None):
            self._write_audio_frame(mono_frame, self.loop.time())
        if self.writer is not None:
            self.writer.release()
        self.audio_file.close()
        with (self.out / "client_video_frames.csv").open("w", encoding="utf-8", newline="") as handle:
            handle.write("frame_index,elapsed_s\n")
            for index, timestamp in enumerate(self.video_times):
                handle.write(f"{index},{timestamp - self.started if hasattr(self, 'started') else ''}\n")
        with (self.out / "client_audio_activity.csv").open("w", encoding="utf-8", newline="") as handle:
            handle.write("elapsed_s,rms,request_ids\n")
            for item in self.audio_observations:
                handle.write(f"{item['elapsed_s']},{item['rms']},{item['request_ids']}\n")


async def main():
    global PROMPT
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=E2E_CASES)
    parser.add_argument("--avatar", required=True)
    parser.add_argument("--tts", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8011")
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--model-name", default="upstream-configured")
    parser.add_argument("--mode", choices=("chat", "echo"), default="chat")
    parser.add_argument("--skip-interruption", action="store_true")
    parser.add_argument("--single-request", action="store_true", help="Observe one complete reply without an interruption")
    parser.add_argument("--track-tts-segments", action="store_true", help="Wait for all queued segments of each reply")
    parser.add_argument("--min-requests", type=int, default=3)
    parser.add_argument("--reply-timeout", type=int, default=60)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--service-events", type=Path,
                        help="Read a running server's JSONL log while saving this session separately")
    args = parser.parse_args()
    if min(args.duration, args.min_requests, args.reply_timeout) < 1:
        parser.error("duration, min-requests and reply-timeout must be positive")
    if args.single_request and args.min_requests != 1:
        parser.error("single-request requires --min-requests 1")
    if args.prompt_file:
        PROMPT = args.prompt_file.read_text(encoding="utf-8-sig").strip()
        if not PROMPT:
            parser.error("prompt file is empty")
    args.out.mkdir(parents=True, exist_ok=True)
    capture = Capture(args.out)
    capture.mode = args.mode
    capture.skip_interruption = args.skip_interruption or args.single_request
    capture.single_request = args.single_request
    capture.track_tts_segments = args.track_tts_segments
    capture.reply_timeout = args.reply_timeout
    started_utc = datetime.now(timezone.utc).isoformat()
    try:
        await capture.start_emotion()
        await capture.connect(args.base_url, args.avatar, args.tts)
        await capture.run(args.base_url, args.service_events or args.out / "service_events.jsonl",
                          args.duration, args.case)
    except Exception as exc:
        capture.failures.append({"event": "client_exception", "error": repr(exc)})
    finally:
        await capture.close()
    window_times = [t for t in capture.video_times if hasattr(capture, "started") and capture.started <= t <= capture.started + args.duration]
    window_span = window_times[-1] - window_times[0] if len(window_times) > 1 else 0
    completed_replies = None
    if capture.track_tts_segments and capture.skip_interruption:
        completed_replies = sum("reply_playback_complete_s" in item for item in capture.metrics)
        if completed_replies < args.min_requests:
            capture.failures.append({"event": "insufficient_completed_replies",
                                     "completed": completed_replies, "required": args.min_requests})
    result = {
        "case_id": args.case,
        "avatar": args.avatar,
        "tts": args.tts,
        "model_name": args.model_name,
        "prompt": PROMPT,
        "interrupt_text": os.getenv("CIVAL_INTERRUPT_TEXT") or PROMPT,
        "emotion_by_request": capture.emotions,
        "session_id": capture.session_id,
        "request_count": len(capture.metrics),
        "completed_reply_count": completed_replies,
        "planned_duration_s": args.duration,
        "reply_timeout_s": args.reply_timeout,
        "observed_duration_s": capture.duration_observed_s,
        "started_utc": started_utc,
        "metrics": capture.metrics,
        "interruptions": capture.interruptions,
        "failures": capture.failures,
        "status": measurement_status(capture.metrics, capture.failures, capture.duration_observed_s, args.duration, args.min_requests),
        "mode": args.mode,
        "minimum_requests": args.min_requests,
        "interruption_requested": not capture.skip_interruption,
        "single_request": args.single_request,
        "received_video_frames": len(capture.video_times),
        "video_frame_span_s": round(capture.video_times[-1] - capture.video_times[0], 6) if len(capture.video_times) > 1 else None,
        "session_received_video_fps": round((len(window_times) - 1) / window_span, 3) if window_span > 0 else None,
        "audio_sample_rate": capture.audio_rate,
        "audio_capture": {
            "input_format": capture.audio_input_format,
            "input_layout": capture.audio_input_layout,
            "input_channels": capture.audio_input_channels,
            "output_channels": 1,
            "output_samples": capture.audio_output_samples,
            "output_duration_s": round(capture.audio_output_samples / capture.audio_rate, 3) if capture.audio_rate else None,
            "near_clip_sample_percent": round(100 * capture.audio_near_clip_samples / capture.audio_output_samples, 5) if capture.audio_output_samples else None,
            "nonzero_sample_percent": round(100 * capture.audio_nonzero_samples / capture.audio_output_samples, 3) if capture.audio_output_samples else None,
            "conversion": "PyAV AudioResampler s16 mono 48kHz; respects input format/layout and downmixes packed stereo",
        },
        "notes": "Client receives decoded WebRTC frames/audio; subjective A/V rating requires human review.",
    }
    (args.out / "client_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"case_id": args.case, "request_count": len(capture.metrics), "observed_duration_s": capture.duration_observed_s}, ensure_ascii=False))

    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
