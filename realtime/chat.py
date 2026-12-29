"""Streaming text input for LiveTalking's existing paired 25 Hz video / 50 Hz audio pipeline."""
from contextlib import closing, nullcontext
import logging
from time import perf_counter, sleep
from uuid import uuid4


def segments(tokens):
    """Emit a short opening clause, then prefer longer natural breaks."""
    buf = ""
    first = True
    for token in tokens:
        for char in token:
            # Avoid splitting decimal values or ASCII words at chunk boundaries.
            if buf.endswith(".") and not (buf[-2:-1].isdigit() and char.isdigit()) and char.isspace():
                yield buf.strip()
                buf, first = "", False
            buf += char
            n = len(buf.strip())
            strong = char in "。！？!?\n"
            pause = char in "，、,；;：:" and n >= (5 if first else 16)
            limit = n >= (14 if first else 32) and (char.isspace() or "一" <= char <= "鿿")
            if n and (strong or pause or limit) and any(c.isalnum() for c in buf):
                yield buf.strip()
                buf, first = "", False
    if any(c.isalnum() for c in buf):
        yield buf.strip()


def phrases(tokens):
    """Avoid resetting the acoustic model at list commas and short clauses."""
    buf = ""
    first = True
    boundary = 0
    for token in tokens:
        for char in token:
            buf += char
            n = len(buf.strip())
            if char in "。！？!?\n" and n >= (10 if first else 24):
                boundary = len(buf)
            elif char in "，；;：" and n >= (18 if first else 36):
                boundary = len(buf)
            # Keep a short tail with the previous sentence after the opening.
            if boundary and (first or len(buf) - boundary >= 8):
                cut = boundary
            elif n >= (30 if first else 52) and (char.isspace() or "一" <= char <= "鿿"):
                start = 12 if first else 24
                natural = max(buf.rfind(p, start) for p in "，、；：,; ") + 1
                cut = boundary or natural or len(buf)
            else:
                continue
            if any(c.isalnum() for c in buf[:cut]):
                yield buf[:cut].strip()
                buf, first, boundary = buf[cut:], False, 0
    if any(c.isalnum() for c in buf):
        yield buf.strip()


def llm_response(message, avatar_session, datainfo=None, *, shared_client=None, merge=False):
    from llm import _llm_client, _llm_model
    from cival_e2e_events import record_stage
    info = dict(datainfo or {})
    start = info.setdefault("_cival_request_started_perf", perf_counter())

    def record(name, data=info):
        record_stage(name, start, perf_counter(), data)

    def current():
        stopped = getattr(avatar_session, "quit_event", None)
        return start >= avatar_session.tts.interrupted_at and not (stopped and stopped.is_set())

    def tokens(stream):
        first = True
        for chunk in stream:
            if not current():
                return
            text = chunk.choices[0].delta.content if chunk.choices else None
            if text:
                if first and text.strip():
                    first = False
                    record("llm_first_text")
                yield text

    if not current():
        return
    from realtime.action_lib import ActionController, DEFAULT_DIRECTIVE_PROMPT, DirectiveStreamFilter
    actions = getattr(avatar_session, "_actions", None)
    use_directives = isinstance(actions, ActionController)
    if use_directives:
        actions.on_user_input()
    sys_prompt = DEFAULT_DIRECTIVE_PROMPT if use_directives else "请用自然口语回答，先用简短完整的一句话回应，再按需补充。避免 Markdown。"
    directive_filter = DirectiveStreamFilter() if use_directives else None
    try:
        with (nullcontext(shared_client) if shared_client is not None else _llm_client(avatar_session.opt)) as client:
            stream = client.chat.completions.create(
                model=_llm_model(avatar_session.opt), stream=True,
                messages=[{"role": "system", "content": sys_prompt},
                          {"role": "user", "content": message}])
            with closing(stream):
                split = phrases if merge else segments
                token_iter = directive_filter.feed(tokens(stream)) if directive_filter is not None else tokens(stream)
                for text in split(token_iter):
                    # Only throttle the LLM executor, never the aiohttp request handler.
                    while current() and avatar_session.tts.msgqueue.qsize() >= 2:
                        sleep(0.02)
                    if not current():
                        return
                    data = dict(info, tts_segment_id=uuid4().hex)
                    if directive_filter is not None and directive_filter.latest:
                        if "emotion" in directive_filter.latest:
                            data["action_emotion"] = directive_filter.latest["emotion"]
                        if "action" in directive_filter.latest:
                            data["action_name"] = directive_filter.latest["action"]
                    avatar_session.put_msg_txt(text, data)
                    record("tts_segment_queued", data)
        if current():
            record("llm_response_complete")
    except Exception:
        record("llm_response_error")
        logging.exception("Streaming chat failed")


def guard_playback(source):
    # Keep Whisper's feature and PCM queues aligned. Discard stale pairs only
    # after the inference thread has joined each video frame with both PCM frames.
    anchor = "                res_frame,audio_frames,idx = self.res_frame_queue.get(block=True, timeout=1)"
    watermark = '            cv2.putText(combine_frame, "LiveTalking"'
    if source.count(anchor) != 1 or source.count(watermark) != 1:
        raise RuntimeError("Unsupported LiveTalking playback loop")
    source = source.replace(watermark, """            combine_frame = self._finish_video_frame(combine_frame, idx, current_speaking)
""" + watermark)
    return source.replace(anchor, anchor + """
                if any(self.tts.stale(f.userdata) for f in audio_frames):
                    continue""")
