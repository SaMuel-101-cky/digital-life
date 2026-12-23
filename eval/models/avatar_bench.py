"""Run one offline avatar benchmark from its activated Conda environment."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime

if __package__:
    from .evidence import file_record, gpu_identity, gpu_samples, revision, stage_metrics, write_json
else:
    from evidence import file_record, gpu_identity, gpu_samples, revision, stage_metrics, write_json

def require_valid_output(returncode, has_video, duration):
    if returncode != 0 or not has_video or duration is None or not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("Inference did not produce a valid, probeable video")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["02", "03", "04", "09", "20", "21", "22", "23"])
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--local-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--drive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--echo-config", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "local_models/results/modules")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--musetalk-fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flashhead-no-compile", action="store_true")
    parser.add_argument("--ditto-data-root", type=Path)
    parser.add_argument("--ditto-cfg-pkl", type=Path)
    parser.add_argument("--echomimicv3-steps", type=int, default=8)
    parser.add_argument("--echomimicv3-video-length", type=int, default=81)
    parser.add_argument("--echomimicv3-size", type=int, default=768)
    parser.add_argument("--echomimicv3-gpu-mode", default="sequential_cpu_offload")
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
    gpu = gpu_identity(args.gpu_index)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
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
    if case == "04":
        file_arg(args.echo_config, "--echo-config")
        echo_inputs = [repo / "assets/halfbody_demo/refimag/natural_bk_openhand/0035.png",
                       repo / "assets/halfbody_demo/audio/chinese/echomimicv2_woman.wav"]
        pose = repo / "assets/halfbody_demo/pose/01"
        if not pose.is_dir():
            parser.error(f"Missing EchoMimic pose sequence: {pose}")
        pose_files = sorted(p for p in pose.iterdir() if p.is_file() and p.suffix.lower() in (".npy", ".png", ".jpg"))
        if not pose_files:
            parser.error(f"No pose frames in {pose}")
        inputs = [args.echo_config, *echo_inputs, *pose_files]
    else:
        inputs = [source, drive]
    write_json(root / "inputs.json", {"inputs": [file_record(path) for path in inputs], "gpu": gpu,
                                       "checkout": revision(repo)})
    with (root / "environment.txt").open("w", encoding="utf-8") as log:
        log.write(str(gpu) + "\n" + sys.version + "\n" + sys.executable + "\n")
        for command in (["git", "rev-parse", "HEAD"], [sys.executable, "-m", "pip", "freeze"]):
            if shutil.which(command[0]):
                log.flush()
                subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT)

    def command_for(folder):
        if case == "02":
            config = folder / "muse.json"
            config.write_text(json.dumps({"bench": {"video_path": source, "audio_path": drive}}), encoding="utf-8")
            command = ["-m", "scripts.inference", "--inference_config", str(config),
                    "--result_dir", str(folder), "--unet_model_path", "models/musetalkV15/unet.pth",
                    "--unet_config", "models/musetalkV15/musetalk.json", "--version", "v15",
                    "--ffmpeg_path", str(Path(shutil.which("ffmpeg")).parent)]
            if args.musetalk_fp16:
                command.append("--use_float16")
            return command
        if case == "03":
            # LivePortrait writes a motion template beside its driving video.
            inputs_dir = folder / "inputs"
            inputs_dir.mkdir()
            local_drive = inputs_dir / Path(drive).name
            shutil.copy2(drive, local_drive)
            return ["inference.py", "-s", source, "-d", str(local_drive), "--output-dir", str(folder)]
        if case == "04":
            return ["infer.py", "--config", file_arg(args.echo_config, "--echo-config"),
                    "-W", "768", "-H", "768", "--steps", "30", "--fps", "24"]
        if case in ("20", "21", "22", "23"):
            runner = Path(__file__).resolve().with_name("video_bench_runner.py")
            command = [
                "-B", str(runner), case,
                "--repo", str(repo),
                "--local-root", str(args.local_root.resolve()),
                "--source", source,
                "--drive", drive,
                "--output", str(folder / f"case_{case}.mp4"),
                "--seed", str(args.seed),
            ]
            if case in ("20", "21") and args.flashhead_no_compile:
                command.append("--no-compile")
            if case == "22":
                if args.ditto_data_root:
                    command += ["--ditto-data-root", str(args.ditto_data_root)]
                if args.ditto_cfg_pkl:
                    command += ["--ditto-cfg-pkl", str(args.ditto_cfg_pkl)]
            if case == "23":
                command += [
                    "--echomimicv3-steps", str(args.echomimicv3_steps),
                    "--echomimicv3-video-length", str(args.echomimicv3_video_length),
                    "--echomimicv3-size", str(args.echomimicv3_size),
                    "--echomimicv3-gpu-mode", args.echomimicv3_gpu_mode,
                ]
            return command
        return ["inference.py", "--source_image", source, "--driven_audio", drive, "--result_dir", str(folder)]

    for run in range(1, args.runs + 1):
        folder = root / f"run-{run:02}"
        folder.mkdir()
        command = [sys.executable, "-u", *command_for(folder)]
        (folder / "command.json").write_text(json.dumps(command, ensure_ascii=False), encoding="utf-8")
        if case == "04":
            shutil.copy2(args.echo_config, folder / "echo-config.yaml")
        echo_output = repo / "outputs"
        previous = {p: p.stat().st_mtime_ns for p in echo_output.rglob("*.mp4")} if case == "04" else {}
        log_path = folder / "inference.log"
        print(f"Run {run}: {folder}", flush=True)
        with gpu_samples(folder / "gpu.csv", args.gpu_index) as sampling:
            start = time.perf_counter()
            with log_path.open("wb") as log, (folder / "inference.stderr.log").open("wb") as errors:
                result = subprocess.run(command, cwd=repo, stdout=log, stderr=errors)
            elapsed = time.perf_counter() - start
        stages = stage_metrics(log_path)
        write_json(folder / "timing.json", {"wall_s": elapsed, "stages": stages, "gpu": sampling,
                                           "returncode": result.returncode})
        inputs_dir = folder / "inputs"
        videos = [path for path in folder.rglob("*.mp4") if inputs_dir not in path.parents]
        if case == "04":
            for index, path in enumerate(sorted(echo_output.rglob("*.mp4"))):
                if previous.get(path) != path.stat().st_mtime_ns:
                    target = folder / f"{index:03}-{path.name}"
                    shutil.copy2(path, target)
                    videos.append(target)
        peak = sampling["peak_mib"]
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
            status = "ok" if result.returncode == 0 and has_video and duration and math.isfinite(duration) and duration > 0 else "failed"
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
