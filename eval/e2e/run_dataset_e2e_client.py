"""Run the performance dataset over one measured WebRTC session."""
import argparse
import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .run_live_e2e_client import Capture
else:
    from run_live_e2e_client import Capture


def trigger_input(case, cases_by_id, mode):
    """Use the linked case when available, including in filtered datasets."""
    base = cases_by_id.get(case.get("base_case_id"))
    if base:
        return base["text" if mode == "chat" else "echo_reference_reply"]
    return case["trigger_text" if mode == "chat" else "echo_trigger_reply"]


def reply_length(text, expected):
    if text is None:
        return {"reply_chars": None, "reply_length_in_range": None}
    low, high = map(int, expected.split("-"))
    count = len(text.strip())
    return {"reply_chars": count, "reply_length_in_range": low <= count <= high}


async def run(args):
    import aiohttp

    data = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    cases = data["cases"]
    protocol = data["protocol"]
    cases_by_id = {case["id"]: case for case in cases}
    total_trials = sum(case.get("recommended_repeats", protocol[case["type"] + "_repeat_count"])
                       for case in cases)
    capture = Capture(args.out)
    capture.mode = args.mode
    capture.track_tts_segments = True
    capture.case_id = args.case
    capture.started = capture.loop.time()
    capture.reply_timeout = args.reply_timeout
    capture.event_path = args.out / "service_events.jsonl"
    rows, failures, interruptions = [], [], []
    started_utc = datetime.now(timezone.utc).isoformat()

    def write_progress(status):
        report = {
            "case_id": args.case, "avatar": args.avatar, "tts": args.tts,
            "mode": args.mode, "dataset": str(args.dataset), "started_utc": started_utc,
            "status": status, "request_count": len(rows), "total_trials": total_trials,
            "completed_reply_count": sum(r.get("success", False) for r in rows),
            "metrics": rows, "interruptions": interruptions, "failures": failures,
            "observed_duration_s": round(capture.loop.time() - capture.started, 3),
            "notes": "Warmup is excluded. Received media is recorded in client_video.mp4 and client_audio.wav.",
        }
        (args.out / "client_metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    async def send(session, text, interrupt=False):
        rid = str(uuid.uuid4())
        sent = capture.loop.time()
        capture._write_activity(rid, True)
        await capture.post_chat(args.base_url, session, rid, interrupt, text)
        deadline = sent + args.reply_timeout
        response = await capture._wait_reply(capture.event_path, rid, sent, deadline)
        if response and response.get("event") == "llm_response_error":
            raise RuntimeError("LLM response error")
        if rid not in capture.audio_first or capture._first_received_video_for(rid) is None:
            raise RuntimeError("First audio or video was not received")
        return rid, sent, response, deadline

    async def finish(rid, deadline):
        if args.mode == "chat":
            event = await capture.wait_service_event(capture.event_path, rid, "llm_response_complete", deadline)
            if not event or event.get("event") != "llm_response_complete":
                raise RuntimeError("LLM completion not observed")
        if not await capture._wait_audio_idle(rid, deadline):
            raise RuntimeError("Reply audio did not finish")
        capture._write_activity(rid, False)

    def measured_reply_length(rid, case, echo_key):
        if args.mode == "echo":
            text = case.get(echo_key)
        else:
            text = next((event.get("text") for event in reversed(capture.events)
                         if event.get("event") == "chat_reply" and event.get("request_id") == rid), None)
        return reply_length(text, case["expected_reply_chars"])

    try:
        await capture.connect(args.base_url, args.avatar, args.tts)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            for n in range(protocol.get("warmup_runs", 1)):
                try:
                    first = cases[0]
                    text = (trigger_input(first, cases_by_id, args.mode) if first["type"] == "interrupt"
                            else first["text" if args.mode == "chat" else "echo_reference_reply"])
                    rid, _, _, deadline = await send(session, text)
                    await finish(rid, deadline)
                except Exception as exc:
                    failures.append({"event": "warmup_failed", "error": str(exc)})
            write_progress("running")
            for case in cases:
                for repeat in range(1, case.get("recommended_repeats", protocol[case["type"] + "_repeat_count"]) + 1):
                    row = {"dataset_case": case["id"], "repeat": repeat, "success": False}
                    try:
                        interrupt = case["type"] == "interrupt"
                        text = (trigger_input(case, cases_by_id, args.mode) if interrupt else
                                case["text" if args.mode == "chat" else "echo_reference_reply"])
                        rid, sent, response, deadline = await send(session, text)
                        row.update(capture.summarize_request(rid, sent, response))
                        if interrupt:
                            await asyncio.sleep(4)
                            markers = capture.audio_events.get(rid, [])
                            if not markers or markers[-1]["status"] != "start":
                                raise RuntimeError("Trigger playback ended before interruption")
                            key = "interrupt_text" if args.mode == "chat" else "echo_interrupt_reply"
                            new_id, at, result, deadline = await send(session, case[key], True)
                            recovery = capture.summarize_request(new_id, at, result, True)
                            recovery.update(dataset_case=case["id"], repeat=repeat,
                                interrupt_to_first_audio_s=round(capture.audio_first[new_id] - at, 6),
                                interrupt_to_first_video_frame_s=round(capture._first_received_video_for(new_id) - at, 6))
                            await finish(new_id, deadline)
                            recovery.update(measured_reply_length(new_id, case, "echo_interrupt_reply"))
                            interruptions.append(recovery)
                            row["recovery"] = recovery
                        else:
                            await finish(rid, deadline)
                            row.update(measured_reply_length(rid, case, "echo_reference_reply"))
                        row.update(capture.finalize_metrics([row])[0])
                        row["success"] = True
                    except Exception as exc:
                        failures.append({"event": "trial_failed", "dataset_case": case["id"],
                                         "repeat": repeat, "error": str(exc)})
                        # Clear any outstanding speech before the next trial.
                        try:
                            async with session.post(args.base_url + "/interrupt_talk",
                                    json={"sessionid": capture.session_id}) as res:
                                res.raise_for_status()
                        except Exception:
                            pass
                    rows.append(row)
                    write_progress("running")
    except Exception as exc:
        failures.append({"event": "session_failed", "error": str(exc)})
    finally:
        await capture.close()
        write_progress("completed" if rows and not failures else "failed")
    return int(bool(failures) or not rows)


def main():
    parser = argparse.ArgumentParser()
    for name in ("case", "avatar", "tts", "base-url", "model-name"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--mode", choices=("chat", "echo"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--min-requests", type=int, default=1)
    parser.add_argument("--reply-timeout", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
