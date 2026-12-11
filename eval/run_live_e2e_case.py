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
REPO = HERE.parent

def build_server_command(local_root, model, avatar, tts, tts_server, port, llm_provider, llm_model, *, portrait=None, worker_port=9871):
    python = local_root / "local_models/envs/livetalking/python.exe"
    if model == "liveportrait":
        command = [str(python), "-u", str(REPO / "run_liveportrait.py"), "--local-root", str(local_root),
                   "--portrait", str(portrait or local_root / "test_assets/video/portrait.png"),
                   "--worker-port", str(worker_port), "--tts", tts,
                   "--tts-server", tts_server or "http://127.0.0.1:9881"]
    elif tts == "cosyvoice":
        command = [str(python), "-u", str(REPO / "run_cosyvoice.py"),
                   "--local-root", str(local_root), "--tts-server", tts_server or "http://127.0.0.1:9881"]
    else:
        command = [str(python), "-u", str(HERE / "launch_livetalking.py"),
                   "--livetalking", str(local_root / "LiveTalking"), "--tts", tts]
        if tts_server:
            command += ["--TTS_SERVER", tts_server]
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
    parser.add_argument("--case", required=True, choices=[f"E2E-0{i}" for i in range(1, 6)])
    parser.add_argument("--model", required=True, choices=("wav2lip", "musetalk", "liveportrait"))
    parser.add_argument("--avatar", required=True)
    parser.add_argument("--tts", required=True, choices=("cosyvoice", "edgetts", "gpt-sovits"))
    parser.add_argument("--local-root", type=Path, default=REPO)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--tts-server", default="")
    parser.add_argument("--ref-file", default="")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--worker-port", type=int, default=9871)
    parser.add_argument("--mode", choices=("chat", "echo"), default="chat")
    parser.add_argument("--llm-provider", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--duration", type=int, default=180)
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--min-requests", type=int, default=3)
    parser.add_argument("--skip-interruption", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.duration < 1 or args.min_requests < 1:
        parser.error("duration and min-requests must be positive")
    local = args.local_root.resolve()
    command, cwd = build_server_command(local, args.model, args.avatar, args.tts,
                                        args.tts_server, args.port, args.llm_provider, args.llm_model,
                                        portrait=args.portrait.resolve() if args.portrait else None, worker_port=args.worker_port)
    command += ["--batch_size", str(args.batch_size)]
    if args.ref_file:
        command += ["--REF_FILE", args.ref_file]
    if args.dry_run:
        print(json.dumps({"command": command, "cwd": str(cwd), "mode": args.mode}, indent=2))
        return
    if port_open(args.port):
        parser.error(f"Port {args.port} is occupied; select another port")
    if not Path(command[0]).is_file() or not cwd.is_dir():
        parser.error("LiveTalking checkout/interpreter not found under local-root")
    shell = shutil.which("pwsh")
    if not shell:
        parser.error("PowerShell 7 (pwsh) is required for the GPU sampler")
    out_root = (args.output_root or local / "local_models/results/eval").resolve()
    out = out_root / (args.case + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True)
    env = os.environ.copy()
    env.update(CIVAL_E2E_RUN_DIR=str(out), CIVAL_E2E_CASE=args.case,
               CIVAL_E2E_REQUEST_ID="supervisor", PYTHONUNBUFFERED="1")
    stop = out / "sampling.stop"
    server = sampler = None
    record = {"case_id": args.case, "mode": args.mode, "avatar_model": args.model, "tts": args.tts,
              "duration_planned_seconds": args.duration, "status": "failed", "local_root": str(local)}
    if args.model == "liveportrait":
        record["portrait"] = str(args.portrait.resolve() if args.portrait else local / "test_assets/video/portrait.png")
        record["worker_port"] = args.worker_port
    record["source_revisions"] = {
        "integration": source_revision(REPO),
        "LiveTalking": source_revision(local / "LiveTalking"),
        "CosyVoice": source_revision(local / "local_models/repos/tts/CosyVoice"),
    }
    if args.model == "liveportrait":
        record["source_revisions"]["FasterLivePortrait"] = source_revision(local / "local_models/repos/avatar_animation/FasterLivePortrait")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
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
            server = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr, creationflags=flags)
            deadline = time.monotonic() + 600
            while not port_open(args.port):
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("LiveTalking not ready; see server logs")
                time.sleep(0.5)
            client = [command[0], "-u", str(HERE / "run_live_e2e_client.py"), "--case", args.case,
                      "--avatar", args.avatar, "--tts", args.tts, "--base-url", f"http://127.0.0.1:{args.port}",
                      "--duration", str(args.duration), "--mode", args.mode, "--min-requests", str(args.min_requests),
                      "--model-name", args.llm_model or "upstream-configured", "--out", str(out)]
            if args.prompt_file:
                client += ["--prompt-file", str(args.prompt_file.resolve())]
            if args.skip_interruption:
                client.append("--skip-interruption")
            with (out / "client.log").open("wb") as log:
                result = subprocess.run(client, env=env, stdout=log, stderr=subprocess.STDOUT)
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
