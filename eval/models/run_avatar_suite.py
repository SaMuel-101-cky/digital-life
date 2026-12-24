"""Measure independent model workloads using their local runtimes."""
import argparse
import asyncio
import csv
from datetime import datetime
import json
import math
import os
import platform
import re
from pathlib import Path
import subprocess
from statistics import mean
import sys
import time
import wave

if __package__:
    from .evidence import file_record, gpu_identity, gpu_samples, revision, stage_metrics, write_csv, write_json
else:
    from evidence import file_record, gpu_identity, gpu_samples, revision, stage_metrics, write_csv, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from integrations.tts.engines import NEW_TTS_CASES, TTS_SPECS

NEW_VIDEO_CASES = ("20", "21", "22", "23")
AVATARS = {
    "02": ("MuseTalk", "musetalk", "speech.wav"),
    "03": ("LivePortrait", "liveportrait", "driving.mp4"),
    "04": ("echomimic_v2", "echomimicv2", None),
    "09": ("SadTalker", "sadtalker", "speech.wav"),
    "20": ("SoulX-FlashHead", "flashhead", "speech.wav"),
    "21": ("SoulX-FlashHead", "flashhead", "speech.wav"),
    "22": ("ditto-talkinghead", "ditto", "speech.wav"),
    "23": ("echomimic_v3", "echomimicv3", "speech.wav"),
}
AUDIO_ENVS = {
    "05": "cosyvoice",
    "06": "gsv",
    "07": "openvoice/Scripts",
    "08": "emotion",
    "10": "livetalking",
    **{spec.case: spec.env for spec in TTS_SPECS},
}
MODELS = {
    **dict(zip((f"{i:02d}" for i in range(1, 11)),
               ("Wav2Lip", "MuseTalk", "LivePortrait", "EchoMimic V2", "CosyVoice 2",
                "GPT-SoVITS", "OpenVoice V2 + MeloTTS", "emotion2vec", "SadTalker", "Qwen2-Audio"))),
    **{spec.case: spec.name for spec in TTS_SPECS},
    "20": "SoulX-FlashHead Lite",
    "21": "SoulX-FlashHead Pro",
    "22": "Ditto-TalkingHead",
    "23": "EchoMimic V3 Flash",
}
TTS_CASES = ("05", "06", "07") + NEW_TTS_CASES
CPU_CASES = ("08", "16")


def playback_error(row):
    if row.get("upload_to_first_audio_ms") is None:
        return "No non-silent audio after upload"
    if not row.get("decoded_video_frames"):
        return "No decoded video during WAV playback"
    if not row.get("playback_complete"):
        return "Missing WAV playback boundary or truncated media"
    return None


def playback_metrics(sent, ack, first, start, end, video_times, finished):
    # Count only frames in the playback window, excluding the waiting loop.
    frames = sum(start <= t <= end for t in video_times) if start is not None and end is not None else 0
    return dict(http_ack_ms=round((ack - sent) * 1000, 1),
                upload_to_first_audio_ms=round((first - sent) * 1000, 1) if first is not None else None,
                decoded_video_frames=frames,
                playback_complete=finished and frames > 0 and first is not None and first <= end)


async def wav_trial(wav, port):
    from aiohttp import ClientSession, ClientTimeout, FormData
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    import numpy as np

    with wave.open(str(wav), "rb") as source:
        duration = source.getnframes() / source.getframerate()
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pc.addTransceiver("audio", direction="recvonly")
    pc.addTransceiver("video", direction="recvonly")
    loop = asyncio.get_running_loop()
    channel = pc.createDataChannel("events")
    channel_ready, ready, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    channel.on("open", channel_ready.set)
    # /humanaudio does not forward request IDs. Each connection carries one WAV.
    sent = start = end = first = None
    video_times = []
    last = {"audio": None, "video": None}

    @channel.on("message")
    def on_message(message):
        nonlocal start, end
        if sent is None:
            return
        try:
            data = json.loads(message)
        except (ValueError, TypeError):
            return
        event = data.get("status") if isinstance(data, dict) else None
        if event == "start" and start is None:
            start = loop.time()
        elif event == "end" and start is not None and end is None:
            end = loop.time()

    async def receive(track):
        nonlocal first
        while True:
            frame = await track.recv()
            now = loop.time()
            last[track.kind] = now
            if None not in last.values():
                ready.set()
            if sent is None:
                continue
            if track.kind == "video":
                video_times.append(now)
            elif first is None:
                pcm = frame.to_ndarray().astype(np.float64)
                if np.sqrt(np.mean(pcm ** 2)) >= 262:
                    first = now
            if end is not None and min(last.values()) >= end:
                finished.set()
    tasks = []
    @pc.on("track")
    def on_track(track):
        tasks.append(asyncio.create_task(receive(track)))

    try:
        async with ClientSession(base_url=f"http://127.0.0.1:{port}",
                                 timeout=ClientTimeout(total=40)) as client:
            await pc.setLocalDescription(await pc.createOffer())
            async with client.post("/offer", json={
                "sdp": pc.localDescription.sdp, "type": pc.localDescription.type,
                "avatar": "wav2lip256_avatar1"
            }) as response:
                response.raise_for_status()
                answer = await response.json()
            await pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
            await asyncio.wait_for(channel_ready.wait(), 30)
            await asyncio.wait_for(ready.wait(), 30)
            with wav.open("rb") as handle:
                form = FormData()
                form.add_field("sessionid", str(answer["sessionid"]))
                form.add_field("file", handle, filename=wav.name, content_type="audio/wav")
                sent = loop.time()
                async with client.post("/humanaudio", data=form) as response:
                    response.raise_for_status()
                    reply = await response.json()
                    if reply.get("code") != 0:
                        raise RuntimeError(str(reply))
            ack = loop.time()
            try:
                await asyncio.wait_for(finished.wait(), duration + 30)
            except asyncio.TimeoutError:
                pass  # Preserve partial observations for diagnosis.
            return playback_metrics(sent, ack, first, start, end, video_times, finished.is_set())
    finally:
        for task in tasks:
            task.cancel()
        await pc.close()
        await asyncio.gather(*tasks, return_exceptions=True)


def stamped_dir(root):
    parent = root / datetime.now().strftime("suite-%Y%m%d-%H%M%S-%f")
    parent.mkdir(parents=True)
    return parent


def run_wav(args, case_dir, command, env, gpu):
    from urllib.request import urlopen
    from urllib.error import URLError

    url = f"http://127.0.0.1:{args.port}/"

    def listening():
        try:
            with urlopen(url, timeout=1):
                return True
        except URLError:
            return False

    import socket
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError(f"Port {args.port} is occupied")
    wav = args.assets_root / "speech.wav"
    live = args.local_root / "LiveTalking"
    avatar = live / "data/avatars/wav2lip256_avatar1"
    inputs = [wav, live / "models/wav2lip.pth", avatar / "coords.pkl"]
    write_json(case_dir / "inputs.json", {"inputs": [file_record(path) for path in inputs],
                                           "avatar": str(avatar), "revision": revision(live)})
    raw = case_dir / "server.log"
    rows = []
    with (
        gpu_samples(case_dir / "gpu.csv", gpu["index"]) as samples,
        raw.open("wb") as log,
        (case_dir / "server.stderr.log").open("wb") as errors,
    ):
        server = subprocess.Popen(command, cwd=live, env=env, stdout=log, stderr=errors)
        try:
            deadline = time.monotonic() + 120
            while not listening():
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("LiveTalking failed to start. See server.log.")
                time.sleep(0.5)
            for trial in range(1, args.runs + 1):
                row = {"case": args.label + "-01", "trial": trial}
                try:
                    row.update(asyncio.run(wav_trial(wav, args.port)))
                    problem = playback_error(row)
                    if problem:
                        raise RuntimeError(problem)
                    row["status"] = "ok"
                except Exception as error:
                    row.update(status="failed", playback_complete=False, error=str(error) or type(error).__name__)
                rows.append(row)
                write_csv(case_dir / "realtime.csv", rows)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    results = [row["upload_to_first_audio_ms"] for row in rows if row["status"] == "ok"]
    status = "ok" if len(results) == args.runs else "failed"
    metrics = stage_metrics(raw)
    if metrics.get("generate_windows", 0) < args.runs:
        metrics["timing_status"] = "incomplete"
    metrics.update(attempted=args.runs, successful=len(results))
    if results:
        metrics["upload_to_first_audio_ms"] = mean(results)
    return status, metrics, samples


def case_command(args, case, output_root, case_dir):
    local = args.local_root / "local_models"
    envs = local / "envs"
    if case == "01":
        command = [str(envs / "livetalking/python.exe"), "-u", "app.py", "--transport", "webrtc",
                   "--model", "wav2lip", "--avatar_id", "wav2lip256_avatar1",
                   "--listenport", str(args.port), "--batch_size", str(args.wav2lip_batch)]
        return command, args.local_root / "LiveTalking"
    if case in AVATARS:
        repo_name, env_name, drive = AVATARS[case]
        repo = local / "repos/avatar_animation" / repo_name
        command = [str(envs / env_name / "python.exe"), "-B", str(HERE / "avatar_bench.py"), case,
                   "--repo", str(repo), "--runs", str(args.runs), "--out", str(output_root),
                   "--label", args.label, "--gpu-index", str(args.gpu_index)]
        if case == "04":
            command += ["--echo-config", str(args.echo_config or repo / "configs/prompts/infer.yaml")]
        else:
            source_path = getattr(args, "video_source", None) or args.assets_root / "portrait.png"
            drive_path = getattr(args, "video_drive", None) or args.assets_root / drive
            command += ["--source", str(source_path), "--drive", str(drive_path)]
        if case == "02" and args.musetalk_fp16:
            command += ["--musetalk-fp16"]
        if case in NEW_VIDEO_CASES:
            command += ["--local-root", str(args.local_root), "--seed", str(args.seed)]
            if case in ("20", "21") and getattr(args, "flashhead_no_compile", False):
                command += ["--flashhead-no-compile"]
            if case == "22":
                if getattr(args, "ditto_data_root", None):
                    command += ["--ditto-data-root", str(args.ditto_data_root)]
                if getattr(args, "ditto_cfg_pkl", None):
                    command += ["--ditto-cfg-pkl", str(args.ditto_cfg_pkl)]
            if case == "23":
                command += [
                    "--echomimicv3-steps", str(getattr(args, "echomimicv3_steps", 8)),
                    "--echomimicv3-video-length", str(getattr(args, "echomimicv3_video_length", 81)),
                    "--echomimicv3-size", str(getattr(args, "echomimicv3_size", 768)),
                    "--echomimicv3-gpu-mode", str(getattr(args, "echomimicv3_gpu_mode", "sequential_cpu_offload")),
                ]
        return command, repo
    interpreter = (args.qwen_python if case == "10" else None) or envs / AUDIO_ENVS[case] / "python.exe"
    args_by_name = {"root": args.local_root, "out": case_dir, "reference": args.reference,
                    "transcript": args.transcript, "texts": args.texts, "audio": args.audio,
                    "qwen-model": args.qwen_model, "tts-rounds": args.tts_rounds,
                    "emotion-runs": args.emotion_runs, "threads": args.threads, "seed": args.seed}
    command = [str(interpreter), "-B", "-u", str(HERE / "audio_bench.py"), case]
    for name, value in args_by_name.items():
        command += ["--" + name, str(value)]
    return command, args.local_root


def runtime_environment(interpreter, local, gpu):
    env = os.environ.copy()
    folder = Path(interpreter).parent
    env["PATH"] = os.pathsep.join((str(folder), str(folder / "Library/bin"),
                                  str(local / "local_models/envs/ffmpeg/Library/bin"), env.get("PATH", "")))
    env["PYTHONIOENCODING"] = "utf-8"
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def offline_results(case_dir, count):
    # Each model invocation has one timestamp directory and one main output per run.
    summaries = list(case_dir.glob("*/summary.csv"))
    if not summaries:
        return {"attempted": count, "successful": 0, "timing_status": "incomplete"}, {}
    summary, = summaries
    with summary.open(encoding="utf-8-sig", newline="") as file:
        trials = list(csv.DictReader(file))
    runs = {}
    for row in trials:
        number = int(row["run"])
        output = Path(row["output"])
        if (row["status"] != "ok" or not 1 <= number <= count
                or output.stem.lower().endswith(("_concat", "_woa_sig"))
                or not output.is_file()):
            continue
        duration = float(row["video_s"] or 0)
        if math.isfinite(duration) and duration > 0:
            runs.setdefault(number, row)
    metrics = {"attempted": count, "successful": len(runs)}
    if runs:
        for key in ("wall_s", "video_s", "wall_rtf"):
            metrics[key] = mean(float(row[key]) for row in runs.values())
    observations = {}
    for number in range(1, count + 1):
        path = summary.parent / f"run-{number:02d}" / "timing.json"
        if path.is_file():
            observations[number] = json.loads(path.read_bytes())
    timing = {number: observations.get(number, {}).get("stages", {}) for number in runs}
    incomplete = [number for number, row in timing.items()
                  if row.get("timing_status") == "incomplete" or row.get("unpaired_markers")
                  or not row.get("load_s") or not row.get("generate_fps")]
    metrics["timing_status"] = "complete" if len(runs) == count and not incomplete else "incomplete"
    if incomplete:
        metrics["incomplete_timing_runs"] = sorted(incomplete)
    load = [row["load_s"] for row in timing.values() if "load_s" in row]
    generated = [row for row in timing.values() if "generate_fps" in row]
    if load:
        metrics["load_s"] = mean(load)
    if generated:
        metrics["generate_fps"] = sum(row["generated_frames"] for row in generated) / sum(row["generate_s"] for row in generated)
    samples = [row["gpu"] for row in observations.values() if row.get("gpu", {}).get("samples")]
    gpu = {}
    if samples:
        n = sum(row["samples"] for row in samples)
        errors = [row["sampling_error"] for row in samples if row["sampling_error"]]
        gpu = {"samples": n, "peak_mib": max(row["peak_mib"] for row in samples),
               "baseline_mib": samples[0]["baseline_mib"], "sampling_error": " | ".join(errors) or None,
               "util_mean_pct": sum(row["util_mean_pct"] * row["samples"] for row in samples) / n}
    if len(samples) < count:
        gpu["sampling_error"] = f"GPU samples available for {len(samples)}/{count} runs"
    return metrics, gpu


def expected_trials(args, case):
    if case in TTS_CASES:
        if __package__:
            from .audio_bench import short_texts
        else:
            from audio_bench import short_texts
        return args.tts_rounds * len(short_texts(args.texts))
    if case in ("08", "10"):
        return args.emotion_runs
    return args.runs


def completion_error(metrics, expected):
    attempted = metrics.get("attempted", metrics.get("requests", 0))
    successful = metrics.get("successful", 0)
    if attempted != expected or successful != expected:
        return f"Expected {expected} valid results, attempted {attempted}, successful {successful}"
    return None


def excel_values(metrics, samples, status):
    timing_ok = metrics.get("timing_status") != "incomplete" and not metrics.get("unpaired_markers")
    fps = metrics.get("generate_fps") if timing_ok else None
    return {"J": samples["peak_mib"] / 1024 if samples.get("peak_mib") and not samples.get("sampling_error") else None,
            "K": samples.get("util_mean_pct") if not samples.get("sampling_error") else None,
            "L": metrics.get("load_s") if timing_ok else None,
            "M": fps, "N": 1000 / fps if fps else None,
            "O": metrics.get("ttfa_ms"), "P": metrics.get("rtf", metrics.get("wall_rtf")),
            "Q": metrics.get("inference_ms"), "R": {"ok": "已跑通", "failed": "失败", "blocked": "未测"}[status],
            "T": metrics.get("wall_s"), "U": metrics.get("video_s"), "V": metrics.get("upload_to_first_audio_ms"),
            "Z": metrics.get("ttfa_ms_p95")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=[*MODELS, "all", "tts-new", "video-new"], default=["01", "03", "09", "02"])
    parser.add_argument("--runs", type=int, default=3, help="Video process runs or Wav2Lip requests")
    parser.add_argument("--tts-rounds", type=int, default=3)
    parser.add_argument("--emotion-runs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-root", type=Path, default=ROOT)
    parser.add_argument("--assets-root", type=Path, help="Video input directory")
    parser.add_argument("--video-source", type=Path, help="Override the video benchmark portrait path")
    parser.add_argument("--video-drive", type=Path, help="Override the video benchmark driving audio or video path")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--texts", type=Path)
    parser.add_argument("--audio", type=Path, help="Emotion input WAV")
    parser.add_argument("--echo-config", type=Path)
    parser.add_argument("--qwen-python", type=Path)
    parser.add_argument("--qwen-model", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--label", default="M-LOCAL")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--wav2lip-batch", type=int, default=16)
    parser.add_argument("--musetalk-fp16", action="store_true")
    parser.add_argument("--flashhead-no-compile", action="store_true")
    parser.add_argument("--ditto-data-root", type=Path)
    parser.add_argument("--ditto-cfg-pkl", type=Path)
    parser.add_argument("--echomimicv3-steps", type=int, default=8)
    parser.add_argument("--echomimicv3-video-length", type=int, default=81)
    parser.add_argument("--echomimicv3-size", type=int, default=768)
    parser.add_argument("--echomimicv3-gpu-mode", default="sequential_cpu_offload")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.runs, args.tts_rounds, args.emotion_runs, args.threads, args.wav2lip_batch) < 1:
        parser.error("counts and batch size must be positive")
    if args.gpu_index < 0 or not 1 <= args.port <= 65535 or not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("invalid GPU index, port or label")

    args.local_root = args.local_root.resolve()
    assets = args.local_root / "test_assets"
    defaults = dict(assets_root=assets / "video", reference=assets / "tts/reference_seed/reference.wav",
                    transcript=assets / "tts/reference_seed/transcript.txt",
                    texts=assets / "interaction/5 short text.txt", audio=assets / "emotion/demo_16k.wav",
                    qwen_model=args.local_root / "local_models/models/Qwen2-Audio-7B-Instruct",
                    output_root=args.local_root / "local_models/results/modules")
    for key, default in defaults.items():
        value = getattr(args, key)
        setattr(args, key, value.resolve() if value else default)
    for key in ("echo_config", "qwen_python", "video_source", "video_drive"):
        value = getattr(args, key)
        if value:
            setattr(args, key, value.resolve())

    expanded = []
    for item in args.cases:
        if item == "all":
            expanded.extend(MODELS)
        elif item == "tts-new":
            expanded.extend(NEW_TTS_CASES)
        elif item == "video-new":
            expanded.extend(NEW_VIDEO_CASES)
        else:
            expanded.append(item)
    cases = list(dict.fromkeys(expanded))
    output = args.output_root / "suite-<timestamp>" if args.dry_run else stamped_dir(args.output_root)
    if args.dry_run:
        for case in cases:
            cmd, cwd = case_command(args, case, output, output / f"{args.label}-{case}")
            print(json.dumps({"case": case, "model": MODELS[case], "command": cmd,
                              "cwd": str(cwd), "interpreter_exists": Path(cmd[0]).is_file()}, ensure_ascii=False))
        return 0

    print(output, flush=True)
    statuses, rows = [], []
    metadata = {"schema": 1, "machine_label": args.label, "hostname": platform.node(),
                "platform": platform.platform(), "processor": platform.processor(),
                "project_revision": revision(args.local_root),
                "benchmark_files": [file_record(HERE / name) for name in (
                    "run_avatar_suite.py", "avatar_bench.py", "video_bench_runner.py", "audio_bench.py", "evidence.py"
                )], "cases": statuses}
    for case in cases:
        case_id = f"{args.label}-{case}"
        folder = output / case_id
        folder.mkdir()
        command, cwd = case_command(args, case, output, folder)
        detail = {"case": case_id, "model": MODELS[case], "command": command, "cwd": str(cwd)}
        write_json(folder / "command.json", detail)
        metrics, samples = {}, {}
        error = None
        try:
            if not Path(command[0]).is_file() or not cwd.is_dir():
                raise FileNotFoundError(f"Model interpreter or checkout is missing: {command[0]} / {cwd}")
            try:
                gpu = gpu_identity(args.gpu_index) if case not in CPU_CASES else None
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError("nvidia-smi did not identify the selected GPU") from exc
            detail["gpu"] = gpu
            env = runtime_environment(command[0], args.local_root, gpu)
            expected = expected_trials(args, case)
            if case == "01":
                status, metrics, samples = run_wav(args, folder, command, env, gpu)
            else:
                with gpu_samples(folder / "gpu.csv", args.gpu_index if gpu and case not in AVATARS else None) as samples, (
                    folder / "launcher.log"
                ).open("wb") as log:
                    result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
                status = "ok" if result.returncode == 0 else "failed"
                if case in AVATARS:
                    metrics, samples = offline_results(folder, args.runs)
                elif (folder / "summary.json").is_file():
                    metrics = json.loads((folder / "summary.json").read_bytes())
                if result.returncode:
                    error = f"Exit {result.returncode}. See launcher.log."
            reason = completion_error(metrics, expected)
            problems = [msg for msg in (error, reason, samples.get("sampling_error")) if msg]
            if problems:
                status = "failed"
                error = " | ".join(problems)
        except FileNotFoundError as exc:
            status, error = "blocked", str(exc)
        except Exception as exc:
            status, error = "failed", str(exc)

        if case in AVATARS or case == "01":
            metrics.setdefault("timing_status", "incomplete")
        excel = excel_values(metrics, samples, status)
        evidence = {"status": status, "error": error, "metrics": metrics, "gpu_sampling": samples,
                    "excel": excel, **detail}
        write_json(folder / "result.json", evidence)
        statuses.append(evidence)
        rows.append({"case": case_id, "model": MODELS[case], "status": status, "error": error, **metrics,
                     "gpu_baseline_mib": samples.get("baseline_mib"), **excel})
        write_csv(output / "module_metrics.csv", rows)
        write_json(output / "suite.json", metadata)
        warning = " [incomplete video timing]" if metrics.get("timing_status") == "incomplete" else ""
        print(f"{case_id}: {status}" + (f" ({error})" if error else "") + warning, flush=True)
    return int(any(row["status"] != "ok" for row in statuses))


if __name__ == "__main__":
    raise SystemExit(main())
