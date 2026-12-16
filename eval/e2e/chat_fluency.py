"""Summarize decoded WebRTC arrival times from run_live_e2e_client.py."""
import argparse
import csv
import json
from pathlib import Path


def longest_gap(times):
    return round(max((b - a for a, b in zip(times, times[1:])), default=0), 3)


def summarize(folder):
    metrics = json.loads((folder / "client_metrics.json").read_text(encoding="utf-8"))
    with (folder / "client_video_frames.csv").open(encoding="utf-8-sig") as handle:
        frames = [float(row["elapsed_s"]) for row in csv.DictReader(handle) if row["elapsed_s"]]
    with (folder / "client_audio_activity.csv").open(encoding="utf-8-sig") as handle:
        loud = [float(row["elapsed_s"]) for row in csv.DictReader(handle) if row["elapsed_s"]]
    events = [json.loads(line) for line in (folder / "client_events.jsonl").read_text(encoding="utf-8").splitlines()]
    result = dict(status=metrics["status"], fps=metrics["session_received_video_fps"],
                  longest_video_gap_s=longest_gap(frames), turns=[])
    turns = metrics["metrics"]
    for i, turn in enumerate(turns):
        sent = turn["client_send_elapsed_s"]
        end = turns[i+1]["client_send_elapsed_s"] if i+1 < len(turns) else metrics["observed_duration_s"]
        audio = turn["client_first_non_silent_audio_s"]
        video = turn["client_first_reply_video_frame_s"]
        both = max(audio, video) if audio is not None and video is not None else None
        active = [t for t in loud if audio is not None and sent + audio - 0.001 <= t < end]
        item = dict(audio_s=audio, video_s=video, both_s=both, llm_s=turn["llm_first_text_s"],
                    server_audio_s=turn["tts_first_server_audio_s"],
                    longest_loud_gap_s=longest_gap(active) if len(active) > 1 else None)
        if turn["interruption_recovery"]:
            # Approximate the tail of the old reply only before the new start marker.
            starts = [e["client_elapsed_s"] for e in events
                      if e.get("request_id") == turn["request_id"] and e.get("status") == "start"]
            if starts:
                tail = [t for t in loud if sent <= t < min(starts)]
                item["old_audio_tail_estimate_s"] = round(max(tail, default=sent) - sent, 3)
        result["turns"].append(item)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), indent=2))
