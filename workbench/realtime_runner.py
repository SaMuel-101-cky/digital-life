"""Integrate the local realtime pipeline with the experiment's LiveTalking UI."""
import argparse
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Incompatible source anchor: {old}")
    return source.replace(old, new)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("worktree", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tts-port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--avatar", required=True)
    args = parser.parse_args()
    live = ROOT / "LiveTalking"
    os.chdir(live)
    sys.path[:0] = [str(args.worktree), str(ROOT), str(live)]
    from integrations.cosyvoice.launcher import install_plugin
    install_plugin(live, realtime=True)

    # Retain the branch's streaming generation and add the experiment SSE
    # events used by the shared chat panel.
    from realtime import chat as realtime_chat
    from llm import _llm_client
    source = Path(realtime_chat.__file__).read_text(encoding="utf-8-sig")
    source = replace_once(source, '    info = dict(datainfo or {})',
                          '    info = dict(datainfo or {})\n    info.pop("_llm_turn", None)\n    reply = []')
    source = replace_once(source, '                    record("llm_first_text")',
        '                    record("llm_first_text")\n'
        '                    avatar_session.send_msg(json.dumps({"event":"stage_latency","stage":"llm_first_text",'
        '"seconds":perf_counter()-start,"request_id":info.get("request_id")}))')
    source = replace_once(source, '                yield text', '                reply.append(text)\n                yield text')
    source = replace_once(source, '            record("llm_response_complete")',
        '            record("llm_response_complete")\n'
        '            avatar_session.send_msg(json.dumps({"event":"chat_reply","text":"".join(reply),'
        '"request_id":info.get("request_id")}))')
    source = replace_once(source, '        record("llm_response_error")',
        '        record("llm_response_error")\n'
        '        if current():\n'
        '            avatar_session.send_msg(json.dumps({"event":"chat_error","request_id":info.get("request_id")}))')
    bridge = {"json": json}
    exec(compile(source, realtime_chat.__file__, "exec"), bridge)

    app = live / "app.py"
    source = replace_once(app.read_text(encoding="utf-8-sig"), "from llm import llm_response",
                          "from realtime.muse import prepare_model")
    warmup = "        warm_up(opt.batch_size,model)"
    source = replace_once(source, warmup, warmup + "\n        prepare_model(model, opt.batch_size, False)")
    sys.argv = [str(app), "--avatar_id", args.avatar, "--model", "musetalk", "--llm_model", args.model,
                "--batch_size", "4", "--listenport", str(args.port), "--transport", "webrtc",
                "--tts", "cosyvoice", "--TTS_SERVER", f"http://127.0.0.1:{args.tts_port}", "--max_session", "1"]
    with ExitStack() as stack:
        client = stack.enter_context(_llm_client(SimpleNamespace()))
        exec(compile(source, str(app), "exec"),
             {"__name__": "__main__", "__file__": str(app),
              "llm_response": partial(bridge["llm_response"], shared_client=client, merge=True)})


if __name__ == "__main__":
    main()
