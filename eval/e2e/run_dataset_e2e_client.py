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
    first_frame = 0
    label = "WebRTC"
    stage = "正在连接"
    trial_start = capture.started
    active_id = None

    def progress(message):
        elapsed = capture.loop.time() - trial_start
        print(f"[{args.case} {args.mode}] {label} +{elapsed:.0f}s  {message}", flush=True)

    async def heartbeat():
        while True:
            await asyncio.sleep(15)
            detail = ""
            if active_id:
                ended = {m.get("tts_segment_id") for m in capture.audio_events.get(active_id, [])
                         if m["status"] == "end" and not m.get("error")}
                expected = capture._expected_reply_segments(active_id)
                detail = f"，已播完语音段 {len(ended)}/{len(expected) if expected else '?'}"
            progress(stage + detail)

    def write_progress(status):
        frames = len(capture.video_times) - first_frame
        span = capture.video_times[-1] - capture.video_times[first_frame] if frames > 1 else 0
        report = {
            "session_received_video_fps": round((frames - 1) / span, 3) if span > 0 else None,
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
        nonlocal active_id, stage
        rid = str(uuid.uuid4())
        active_id = rid
        stage = ("已发送打断" if interrupt else "发送请求") + "，等待首帧和首音"
        progress(stage)
        sent = capture.loop.time()
        capture._write_activity(rid, True)
        await capture.post_chat(args.base_url, session, rid, interrupt, text)
        deadline = sent + args.reply_timeout
        response = await capture._wait_reply(capture.event_path, rid, sent, deadline)
        if response and response.get("event") == "llm_response_error":
            raise RuntimeError("LLM response error")
        if rid not in capture.audio_first or capture._first_received_video_for(rid) is None:
            raise RuntimeError("First audio or video was not received")
        stage = "已收到音视频"
        progress(stage)
        return rid, sent, response, deadline

    async def finish(rid, deadline):
        nonlocal stage
        if args.mode == "chat":
            stage = "等待 LLM 回复结束"
            event = await capture.wait_service_event(capture.event_path, rid, "llm_response_complete", deadline)
            if not event or event.get("event") != "llm_response_complete":
                raise RuntimeError("LLM completion not observed")
        stage = "等待分段播放结束"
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

    progress(f"正在连接，计划 {total_trials} 次正式测试")
    monitor = asyncio.create_task(heartbeat())
    status = "interrupted"
    try:
        await capture.connect(args.base_url, args.avatar, args.tts)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            for n in range(protocol.get("warmup_runs", 1)):
                label = f"预热 {n+1}"
                trial_start = capture.loop.time()
                try:
                    first = cases[0]
                    text = (trigger_input(first, cases_by_id, args.mode) if first["type"] == "interrupt"
                            else first["text" if args.mode == "chat" else "echo_reference_reply"])
                    rid, _, _, deadline = await send(session, text)
                    await finish(rid, deadline)
                    progress("预热完成")
                except Exception as exc:
                    progress(f"预热失败 {exc}")
                    failures.append({"event": "warmup_failed", "error": str(exc)})
            first_frame = len(capture.video_times)
            write_progress("running")
            for case in cases:
                for repeat in range(1, case.get("recommended_repeats", protocol[case["type"] + "_repeat_count"]) + 1):
                    row = {"dataset_case": case["id"], "repeat": repeat, "success": False}
                    label = f"[{len(rows)+1}/{total_trials}] {case['id']} 第 {repeat} 次"
                    trial_start = capture.loop.time()
                    try:
                        interrupt = case["type"] == "interrupt"
                        text = (trigger_input(case, cases_by_id, args.mode) if interrupt else
                                case["text" if args.mode == "chat" else "echo_reference_reply"])
                        rid, sent, response, deadline = await send(session, text)
                        row.update(capture.summarize_request(rid, sent, response))
                        if interrupt:
                            stage = "等待打断时机"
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
                        progress("成功")
                    except Exception as exc:
                        progress(f"失败 {exc}")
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
        status = "completed" if len(rows) == total_trials and rows and not failures else "failed"
    except Exception as exc:
        status = "failed"
        progress(f"会话失败 {exc}")
        failures.append({"event": "session_failed", "error": str(exc)})
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        write_progress(status)
        progress(f"{status}，正式测试成功 {sum(r['success'] for r in rows)}/{total_trials}，正在保存录制文件")
        await capture.close()
    return int(status != "completed")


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
