"""Run one offline avatar benchmark from its activated Conda environment."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

def require_valid_output(returncode, has_video, duration):
    if returncode != 0 or not has_video or duration is None or duration <= 0:
        raise RuntimeError("Inference did not produce a valid, probeable video")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["02", "03", "04", "09"])
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--drive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--echo-config", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "local_models/results/eval")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--label", default="M-LOCAL", help="Machine/experiment label, e.g. M3080TI")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    repo = args.repo.resolve(strict=True)
    smi = shutil.which("nvidia-smi")
    probe = shutil.which("ffprobe")
    if not smi or not probe or not shutil.which("ffmpeg"):
        parser.error("nvidia-smi, ffmpeg and ffprobe must be on PATH")
    gpu = subprocess.check_output(
        [smi, "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"],
        text=True
    ).strip()
    if len(gpu.splitlines()) != 1:
        parser.error("Offline sampler currently requires one visible GPU: " + gpu)
    subprocess.run([sys.executable, "-c",
                    "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"],
                   cwd=repo, check=True)
    def file_arg(value, name):
        if value is None or not value.is_file():
            parser.error(f"{name} must identify an existing file")
        return str(value.resolve())

    case = args.case
    if case != "04":
        source = file_arg(args.source, "--source")
        drive = file_arg(args.drive, "--drive")
    root = args.out.resolve() / (args.label + "-" + case) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    with (root / "environment.txt").open("w", encoding="utf-8") as log:
        log.write(gpu + "\n" + sys.version + "\n" + sys.executable + "\n")
        for command in (["git", "rev-parse", "HEAD"], [sys.executable, "-m", "pip", "freeze"]):
            if shutil.which(command[0]):
                log.flush()
                subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT)

    def command_for(folder):
        if case == "02":
            config = folder / "muse.json"
            config.write_text(json.dumps({"bench": {"video_path": source, "audio_path": drive}}), encoding="utf-8")
            return ["-m", "scripts.inference", "--inference_config", str(config),
                    "--result_dir", str(folder), "--unet_model_path", "models/musetalkV15/unet.pth",
                    "--unet_config", "models/musetalkV15/musetalk.json", "--version", "v15",
                    "--ffmpeg_path", str(Path(shutil.which("ffmpeg")).parent)]
        if case == "03":
            return ["inference.py", "-s", source, "-d", drive, "--output-dir", str(folder)]
        if case == "04":
            return ["infer.py", "--config", file_arg(args.echo_config, "--echo-config")]
        return ["inference.py", "--source_image", source, "--driven_audio", drive, "--result_dir", str(folder)]

    def sample_gpu(stop, path):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["elapsed_s", "gpu_memory_used_mib"])
            start = time.perf_counter()
            while not stop.is_set():
                sample = subprocess.run(
                    [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True
                )
                value = sample.stdout.strip()
                if sample.returncode == 0 and value.isdecimal():
                    writer.writerow([round(time.perf_counter() - start, 3), int(value)])
                    handle.flush()
                stop.wait(0.25)

    for run in range(1, args.runs + 1):
        folder = root / f"run-{run:02}"
        folder.mkdir()
        command = [sys.executable, "-u", *command_for(folder)]
        (folder / "command.json").write_text(json.dumps(command, ensure_ascii=False), encoding="utf-8")
        if case == "04":
            shutil.copy2(args.echo_config, folder / "echo-config.yaml")
        previous = {p: p.stat().st_mtime_ns for p in repo.rglob("*.mp4")} if case == "04" else {}
        stop = threading.Event()
        monitor = threading.Thread(target=sample_gpu, args=(stop, folder / "gpu.csv"))
        monitor.start()
        start = time.perf_counter()
        print(f"Run {run}: {folder}", flush=True)
        try:
            with (folder / "inference.log").open("wb") as log:
                result = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
        finally:
            elapsed = time.perf_counter() - start
            stop.set()
            monitor.join()
        videos = list(folder.rglob("*.mp4"))
        if case == "04":
            for index, path in enumerate(repo.rglob("*.mp4")):
                if previous.get(path) != path.stat().st_mtime_ns:
                    target = folder / f"{index:03}-{path.name}"
                    shutil.copy2(path, target)
                    videos.append(target)
        with (folder / "gpu.csv").open() as handle:
            peak = max((int(row["gpu_memory_used_mib"]) for row in csv.DictReader(handle)), default=None)
        for video in videos or [None]:
            duration = None
            has_audio = None
            has_video = False
            if video:
                data = subprocess.run([probe, "-v", "error", "-show_format", "-show_streams", "-of", "json",
                                       str(video)], capture_output=True, text=True)
                if data.returncode == 0:
                    metadata = json.loads(data.stdout)
                    streams = metadata.get("streams", [])
                    has_video = any(stream.get("codec_type") == "video" for stream in streams)
                    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
                    value = metadata.get("format", {}).get("duration")
                    if value and value != "N/A":
                        duration = float(value)
            status = "ok" if result.returncode == 0 and has_video and duration else "failed"
            csv_path = root / "summary.csv"
            new = not csv_path.exists()
            with csv_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if new:
                    writer.writerow(["case", "run", "status", "exit_code", "wall_s", "video_s",
                                     "wall_rtf", "sampled_gpu_total_peak_mib", "has_audio", "output"])
                writer.writerow([f"{args.label}-{case}", run, status, result.returncode, round(elapsed, 3),
                                 duration, round(elapsed / duration, 3) if duration and duration > 0 else None,
                                 peak, has_audio, video])
            require_valid_output(result.returncode, has_video, duration)
        if result.returncode != 0 or not videos:
            sys.exit(f"Run did not produce a successful output. See {folder / 'inference.log'}")
    print(root / "summary.csv")



if __name__ == "__main__":
    main()
