"""Phrase-aware streaming chat for FlashHead Lite playback."""
from contextlib import closing
import json
import logging
from time import perf_counter, sleep
from uuid import uuid4

from realtime.chat import phrases


def llm_response(message, avatar_session, datainfo=None):
    from llm import _llm_client, _llm_model
    from cival_e2e_events import record_stage

    info = dict(datainfo or {})
    turn = info.pop("_llm_turn", None)
    info["_flash_turn"] = uuid4().hex
    start = info.setdefault("_cival_request_started_perf", perf_counter())
    reply = []

    def current():
        stop = getattr(avatar_session, "quit_event", None)
        return ((turn is None or avatar_session.active_llm_turn is turn)
                and start >= avatar_session.tts.interrupted_at and not (stop and stop.is_set()))

    def tokens(stream):
        for chunk in stream:
            if not current():
                return
            text = chunk.choices[0].delta.content if chunk.choices else None
            if text:
                if not reply and text.strip():
                    record_stage("llm_first_text", start, perf_counter(), info)
                    avatar_session.send_msg(json.dumps(dict(event="stage_latency", stage="llm_first_text",
                        seconds=perf_counter()-start, request_id=info.get("request_id",""))))
                reply.append(text)
                yield text

    if not current():
        return
    try:
        with _llm_client(avatar_session.opt) as client:
            stream = client.chat.completions.create(
                model=_llm_model(avatar_session.opt), stream=True,
                messages=[{"role": "system", "content": "请用自然口语回答，先简短回应，再按需补充。不要使用 Markdown、表情符号或列表标记。"},
                          {"role": "user", "content": message}])
            with closing(stream):
                for phrase in phrases(tokens(stream)):
                    while current() and avatar_session.tts.msgqueue.qsize() >= 2:
                        sleep(0.02)
                    if not current():
                        return
                    avatar_session.put_msg_txt(phrase, dict(info))
        if current():
            avatar_session.send_msg(json.dumps({"event": "chat_reply", "request_id": info.get("request_id", ""),
                                                "text": "".join(reply)}, ensure_ascii=False))
            record_stage("llm_response_complete", start, perf_counter(), info)
    except Exception:
        logging.exception("FlashHead streaming chat failed")
        if current():
            avatar_session.send_msg(json.dumps({"event": "chat_error", "request_id": info.get("request_id", "")}))
