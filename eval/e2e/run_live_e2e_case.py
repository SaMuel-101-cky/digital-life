"""Portable supervisor for one LiveTalking/WebRTC evaluation case."""
import argparse
import hashlib
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from eval.e2e.e2e_suite import E2E_CASES
from integrations.tts.engines import NEW_TTS_SLUGS, TTS_BY_SLUG

VIDEO_WORKERS = {"liveportrait": 9871, "echomimic_v2": 9872, "flashhead_lite": 9873, "flashhead_pro": 9874, "ditto": 9875}
SUPPORTED_TTS = ("cosyvoice", "edgetts", "gpt-sovits", "openvoice") + NEW_TTS_SLUGS
HTTP_PCM_TTS_PORTS = {
    "openvoice": 9883,
    **{slug: spec.default_port for slug, spec in TTS_BY_SLUG.items()},
}


def resolve_tts_transport(tts: str, tts_server: str) -> tuple[str, str]:
    """Map HTTP-PCM TTS backends onto LiveTalking's generic cosyvoice PCM adapter."""
    if tts in HTTP_PCM_TTS_PORTS:
        server = tts_server or f"http://127.0.0.1:{HTTP_PCM_TTS_PORTS[tts]}"
        return "cosyvoice", server
    return tts, tts_server

def build_server_command(local_root, model, avatar, tts, tts_server, port, llm_provider, llm_model, *, portrait=None, worker_port=None):
    python = local_root / "local_models/envs/livetalking/python.exe"
    if model in VIDEO_WORKERS:
        command = [str(python), "-u", "-m", "integrations.liveportrait.launcher", "--local-root", str(local_root),
                   "--portrait", str(portrait or local_root / "test_assets/video/portrait.png"),
                   "--worker-port", str(worker_port or VIDEO_WORKERS[model]), "--tts", tts,
                   "--tts-server", tts_server or "http://127.0.0.1:9881"]
    elif tts == "cosyvoice":
        command = [str(python), "-u", "-m", "integrations.cosyvoice.launcher",
                   "--local-root", str(local_root), "--tts-server", tts_server or "http://127.0.0.1:9881"]
    else:
        command = [str(python), "-u", str(HERE / "launch_livetalking.py"),
                   "--livetalking", str(local_root / "LiveTalking"), "--tts", tts]
        if tts_server:
            command += ["--TTS_SERVER", tts_server]
    if model == "flashhead_lite" and os.getenv("CIVAL_FLASH_PLAYBACK_BUFFER") == "1":
        command.append("--smooth-chat")
    command += ["--transport", "webrtc", "--model", model, "--avatar_id", avatar,
                "--listenport", str(port), "--max_session", "1"]
    if llm_provider:
        command += ["--llm_provider", llm_provider]
    if llm_model:
        command += ["--llm_model", llm_model]
    return command, local_root / "LiveTalking"

def source_revision(path):
    command = ["git", "-c", f"safe.directory={path.resolve().as_posix()}", "-C", str(path)]
    head = subprocess.run(command + ["rev-parse", "HEAD"], capture_output=True, text=True)
    diff = subprocess.run(command + ["diff", "--binary", "HEAD"], capture_output=True)
    return {"head": head.stdout.strip() if head.returncode == 0 else None,
            "tracked_diff_sha256": hashlib.sha256(diff.stdout).hexdigest() if diff.returncode == 0 else None,
            "tracked_files_modified": bool(diff.stdout)}

def sampling_ok(returncode, summary):
    return returncode == 0 and summary.get("samples", 0) > 0

def find_sampler_shell():
    return shutil.which("pwsh") or shutil.which("powershell")


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(0.25)
        return sock.connect_ex(("127.0.0.1", port)) == 0

def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=E2E_CASES)
    parser.add_argument("--model", required=True, choices=("wav2lip", "musetalk", "liveportrait", "echomimic_v2", "flashhead_lite", "flashhead_pro", "ditto"))
    parser.add_argument("--avatar", required=True)
    parser.add_argument("--tts", required=True, choices=SUPPORTED_TTS)
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--tts-server", default="")
    parser.add_argument("--launcher", type=Path)
    parser.add_argument("--ref-text-file", type=Path)
    parser.add_argument("--ref-file", default="")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--dataset", type=Path, help="Run the performance dataset protocol")
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--worker-port", type=int)
    parser.add_argument("--mode", choices=("chat", "echo"), default="chat")
    parser.add_argument("--llm-provider", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--min-requests", type=int, default=3)
    parser.add_argument("--reply-timeout", type=int, default=60)
    parser.add_argument("--skip-interruption", action="store_true")
    parser.add_argument("--single-request", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.duration, args.min_requests, args.reply_timeout) < 1:
        parser.error("duration, min-requests and reply-timeout must be positive")
    if args.single_request and args.min_requests != 1:
        parser.error("single-request requires --min-requests 1")
    local = args.local_root.resolve()
    out_root = (args.output_root or REPO / "outputs/e2e/single").resolve()
    out = out_root / f"{args.case}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    transport_tts, args.tts_server = resolve_tts_transport(args.tts, args.tts_server)
    command, cwd = build_server_command(local, args.model, args.avatar, transport_tts,
                                        args.tts_server, args.port, args.llm_provider, args.llm_model,
                                        portrait=args.portrait.resolve() if args.portrait else None, worker_port=args.worker_port)
    if args.launcher:
        command = [command[0], "-u", str(args.launcher.resolve()), "--tts", transport_tts] + command[command.index("--transport"):]
        if args.tts_server:
            command += ["--TTS_SERVER", args.tts_server]
    if args.ref_text_file:
        command += ["--REF_TEXT", args.ref_text_file.read_text(encoding="utf-8-sig").strip()]
    command += ["--batch_size", str(args.batch_size)]
    if args.ref_file:
        command += ["--REF_FILE", args.ref_file]
    if args.dry_run:
        print(json.dumps({"command": command, "cwd": str(cwd), "mode": args.mode,
                          "output": str(out)}, indent=2))
        return
    if args.tts == "openvoice":
        from urllib.request import urlopen
        try:
            with urlopen(args.tts_server.rstrip("/") + "/health",timeout=5) as response:
                health = json.load(response)
        except (OSError,ValueError) as exc:
            parser.error(f"Start integrations.openvoice.server first: {exc}")
        if health.get("mode") != "openvoice-v2-melo" or not health.get("ready"):
            parser.error("Expected OpenVoice V2 + MeloTTS service")
    if port_open(args.port):
        parser.error(f"Port {args.port} is occupied; select another port")
    if not Path(command[0]).is_file() or not cwd.is_dir():
        parser.error("LiveTalking checkout/interpreter not found under local-root")
    shell = find_sampler_shell()
    if not shell:
        parser.error("The GPU sampler requires pwsh or Windows PowerShell (powershell)")
    out.mkdir(parents=True)
    env = os.environ.copy()
    key = env.pop("E2E_API_KEY", "")
    endpoint = env.pop("E2E_BASE_URL", "")
    server_env = {}
    if args.mode == "chat" and key and endpoint:
        server_env = {"aliyun-apikey":key, "base-url":endpoint}
    existing_pythonpath = env.get("PYTHONPATH", "")
    env.update(CIVAL_E2E_RUN_DIR=str(out), CIVAL_E2E_CASE=args.case,
               CIVAL_E2E_REQUEST_ID="supervisor", PYTHONUNBUFFERED="1",
               PYTHONPATH=str(REPO) + (os.pathsep + existing_pythonpath if existing_pythonpath else ""))
    stop = out / "sampling.stop"
    server = sampler = None
    record = {"case_id": args.case, "mode": args.mode, "avatar_model": args.model, "tts": args.tts,
              "duration_planned_seconds": args.duration, "reply_timeout_seconds": args.reply_timeout,
              "status": "failed", "local_root": str(local)}
    if args.model in VIDEO_WORKERS:
        record["portrait"] = str(args.portrait.resolve() if args.portrait else local / "test_assets/video/portrait.png")
        record["worker_port"] = args.worker_port or VIDEO_WORKERS[args.model]
        if not args.launcher:
            record["video_generation"] = "segmented"
    record["source_revisions"] = {
        "integration": source_revision(REPO),
        "LiveTalking": source_revision(local / "LiveTalking"),
        "CosyVoice": source_revision(local / "local_models/repos/tts/CosyVoice"),
    }
    if args.model == "liveportrait":
        record["source_revisions"]["FasterLivePortrait"] = source_revision(local / "local_models/repos/avatar_animation/FasterLivePortrait")
    if args.model == "echomimic_v2":
        record["source_revisions"]["echomimic_v2"] = source_revision(local / "local_models/repos/avatar_animation/echomimic_v2")
    if args.model in ("flashhead_lite", "flashhead_pro"):
        record["source_revisions"]["SoulX-FlashHead"] = source_revision(local / "local_models/repos/avatar_animation/SoulX-FlashHead")
    if args.model == "ditto":
        record["source_revisions"]["ditto-talkinghead"] = source_revision(local / "local_models/repos/avatar_animation/ditto-talkinghead")
    if args.tts in ("cosyvoice3", "cosyvoice3-rl"):
        record["source_revisions"]["CosyVoice3"] = source_revision(local / "local_models/repos/tts/CosyVoice3")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        if args.model in VIDEO_WORKERS and not args.launcher:
            # A prior round can exit while its worker is still producing a clip.
            # Wait before starting the next GPU sampling window.
            if str(REPO) not in sys.path:
                sys.path.insert(0, str(REPO))
            from integrations.avatar.render_service import wait_for_idle_renderer
            url = f"http://127.0.0.1:{record['worker_port']}"
            print(f"Waiting for {args.model} worker to be idle at {url}", flush=True)
            record["video_worker"] = wait_for_idle_renderer(url, args.model, Path(record["portrait"]).resolve())
            if args.model == "liveportrait" and record["video_worker"].get("renderer") == "torch":
                native = local / "local_models/repos/avatar_animation/LivePortrait"
                record["source_revisions"]["LivePortrait"] = source_revision(native)
        with (out / "sampler.log").open("wb") as gpu_log, (out / "server.stdout.log").open("wb") as stdout, (out / "server.stderr.log").open("wb") as stderr:
            sampler = subprocess.Popen([shell, "-NoProfile", "-File", str(HERE / "sample_e2e_gpu.ps1"),
                        "-CaseId", args.case, "-OutputRoot", str(out), "-DurationSeconds", "7200",
                        "-GpuIndex", str(args.gpu_index), "-StopFile", str(stop),
                        "-CorrelationFile", str(out / "active_request.json")],
                        stdout=gpu_log, stderr=subprocess.STDOUT, creationflags=flags)
            deadline = time.monotonic() + 20
            while not any(p.stat().st_size > 0 for p in out.rglob("gpu.csv")):
                if sampler.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("GPU sampler not ready; see sampler.log")
                time.sleep(0.2)
            server = subprocess.Popen(command, cwd=cwd, env={**env, **server_env}, stdout=stdout, stderr=stderr, creationflags=flags)
            started = next_report = time.monotonic()
            deadline = started + 600
            while not port_open(args.port):
                if time.monotonic() >= next_report:
                    print(f"[启动] LiveTalking 端口 {args.port}，等待就绪 {time.monotonic()-started:.0f}s", flush=True)
                    next_report = time.monotonic() + 15
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("LiveTalking not ready; see server logs")
                time.sleep(0.5)
            client_script = "run_dataset_e2e_client.py" if args.dataset else "run_live_e2e_client.py"
            client = [command[0], "-u", str(HERE / client_script), "--case", args.case,
                      "--avatar", args.avatar, "--tts", args.tts, "--base-url", f"http://127.0.0.1:{args.port}",
                      "--duration", str(args.duration), "--mode", args.mode, "--min-requests", str(args.min_requests),
                      "--reply-timeout", str(args.reply_timeout),
                      "--model-name", args.llm_model or "upstream-configured", "--out", str(out)]
            # The dataset client already tracks TTS segments internally.
            if args.model in VIDEO_WORKERS and not args.launcher and not args.dataset:
                client.append("--track-tts-segments")
            if args.prompt_file:
                client += ["--prompt-file", str(args.prompt_file.resolve())]
            if args.dataset:
                client += ["--dataset", str(args.dataset.resolve())]
            if args.skip_interruption:
                client.append("--skip-interruption")
            if args.single_request:
                client.append("--single-request")
            with (out / "client.log").open("wb") as log:
                result = subprocess.run(client, env=env, stdout=None if args.dataset else log, stderr=log)
            if (out / "client_metrics.json").exists():
                record["client_metrics"] = json.loads((out / "client_metrics.json").read_text(encoding="utf-8"))
            if result.returncode:
                raise RuntimeError("Measured client failed; see client.log and client_metrics.json")
            if sampler.poll() is not None:
                raise RuntimeError("GPU sampler stopped before the measured client finished")
            record["status"] = record["client_metrics"]["status"]
    except Exception as exc:
        record["error"] = str(exc)
    finally:
        stop_process(server)
        stop.touch()
        if sampler is not None:
            try:
                sampler.wait(timeout=20)
            except subprocess.TimeoutExpired:
                stop_process(sampler)
        summaries = list(out.glob("*-resources-*/summary.json"))
        sampling = json.loads(summaries[0].read_text(encoding="utf-8-sig")) if summaries else {}
        record["gpu_sampling"] = sampling
        if not sampling_ok(sampler.returncode if sampler else None, sampling):
            record["status"] = "failed"
            record.setdefault("error", "GPU sampler did not complete with usable samples")
        record["batch_size"] = args.batch_size
        (out / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": record["status"], "out": str(out), "error": record.get("error")}))
    if record["status"] != "completed":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
