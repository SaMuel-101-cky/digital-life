"""Run the two-person E2E-05 LivePortrait/MuseTalk fusion evaluation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
FFMPEG = Path(r"D:\HKUST\Fumage\ffmpeg-7.1-full_build\bin\ffmpeg.exe")
OLD = ROOT / "outputs/e2e/E2E-05/liveportrait-cosyvoice2/20261215"
GEOMETRY = {"P1": ([94, 83, 220, 215], [157, 174, 43, 29]),
            "P2": ([88, 94, 212, 222], [153, 190, 42, 29])}


def free(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) != 0


def wait_health(process, port, seconds=300):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service on {port} exited with {process.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                data = json.load(r)
                if data.get("ready"):
                    return data
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f"Service on {port} did not become ready")


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--persons", nargs="+", choices=("P1", "P2"), default=["P1", "P2"])
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--config-dir", type=Path, default=OLD,
                        help="Directory containing P1_e2e05_config.json and P2_e2e05_config.json")
    parser.add_argument("--smoke-audio-dir", type=Path,
                        default=ROOT / "outputs/e2e/E2E-05/liveportrait-quality-comparison/20261215")
    parser.add_argument("--musetalk-python", type=Path, default=Path(r"E:\conda_envs\musetalk\python.exe"))
    parser.add_argument("--ffmpeg", type=Path, default=FFMPEG)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    ffmpeg = args.ffmpeg.resolve()
    env["PATH"] = str(ffmpeg.parent) + os.pathsep + env.get("PATH", "")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    envs = ROOT / "local_models/envs"
    results = {}
    for person in args.persons:
        folder = out / person
        folder.mkdir(exist_ok=True)
        for port in (9871, 9873, 9881, 18014):
            if not free(port):
                raise RuntimeError(f"Port {port} is already in use")
        config = args.config_dir.resolve() / f"{person}_e2e05_config.json"
        settings = json.loads(config.read_text(encoding="utf-8-sig"))
        portrait = settings["E2E-05"]["portrait"]
        reference = settings["E2E-03"]["ref_file"]
        transcript = settings["E2E-03"]["ref_text_file"]
        box, mouth = GEOMETRY[person]
        shutil.copy2(config, folder / "e2e_config.json")
        processes, logs = [], []

        def launch(name, command, port):
            log = (folder / (name + ".log")).open("wb")
            logs.append(log)
            p = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, creationflags=flags)
            processes.append(p)
            health = wait_health(p, port)
            print(f"{person} {name} ready {json.dumps(health, ensure_ascii=True)}", flush=True)
            return health

        try:
            launch("musetalk", [args.musetalk_python.resolve(), "-B", "-m", "integrations.musetalk.server",
                    "--repo", ROOT / "local_models/repos/avatar_animation/MuseTalk", "--port", "9873",
                    "--box", *box, "--mouth", *mouth, "--feather", "0.2", "--ffmpeg", ffmpeg], 9873)
            launch("liveportrait", [envs / "liveportrait/python.exe", "-B", "-m", "integrations.liveportrait.worker",
                    "--portrait", portrait, "--port", "9871", "--renderer", "torch", "--eye-lock",
                    "--pose-weight", "0.35", "--fusion-url", "http://127.0.0.1:9873"], 9871)
            wav = args.smoke_audio_dir.resolve() / person / "speech.wav"
            request = Request("http://127.0.0.1:9871/render", data=wav.read_bytes(),
                              headers={"Content-Type": "audio/wav"})
            with urlopen(request, timeout=300) as response:
                data = response.read()
                print(f"{person} service smoke: {len(data)} bytes, {response.headers.get('X-Render-Seconds')}s", flush=True)
            (folder / "smoke.mp4").write_bytes(data)
            subprocess.run([str(ffmpeg), "-v", "error", "-i", str(folder / "smoke.mp4"),
                            "-f", "null", "-"], check=True, env=env)
            if args.smoke_only:
                results[person] = {"smoke": "passed"}
                continue
            launch("cosyvoice", [envs / "cosyvoice/python.exe", "-B", "-m", "integrations.cosyvoice.server",
                    "--mode", "zero-shot", "--prompt-wav", reference, "--prompt-text-file", transcript], 9881)
            with (folder / "suite.log").open("wb") as log:
                suite = subprocess.run([str(envs / "livetalking/python.exe"), "-B",
                    str(ROOT / "eval/e2e/e2e_suite.py"), "--case", "E2E-05", "--config", str(config),
                    "--selected-tts", "cosyvoice", "--step", "both"], cwd=ROOT, env=env,
                    stdout=log, stderr=subprocess.STDOUT)
            lines = (folder / "suite.log").read_text(encoding="utf-8", errors="replace").splitlines()
            suite_root = ROOT / "outputs/e2e/E2E-05"
            base = next((Path(line.strip()) for line in lines
                         if line.strip().startswith(str(suite_root) + os.sep)), None)
            if base is None or not (base / "suite.json").is_file():
                raise RuntimeError(f"Suite failed before producing results, exit {suite.returncode}")
            summary = json.loads((base / "suite.json").read_text(encoding="utf-8"))
            shutil.copy2(base / "suite.json", folder / "suite.json")
            if (base / "metrics.csv").is_file():
                shutil.copy2(base / "metrics.csv", folder / "metrics.csv")
            results[person] = {"suite_exit": suite.returncode, "results": str(base),
                               "jobs": summary["jobs"], "recovery": summary.get("recovery")}
            long = next((j for j in summary["jobs"] if j["job"] == "long" and j.get("path")), None)
            if long:
                review = subprocess.run([str(envs / "livetalking/python.exe"), "-B",
                    str(ROOT / "eval/tools/make_review_video.py"), long["path"]],
                    cwd=ROOT, env=env, capture_output=True, text=True)
                (folder / "review.log").write_text(review.stdout + review.stderr, encoding="utf-8")
                review_file = Path(long["path"]) / "review.mp4"
                if review.returncode == 0 and review_file.is_file():
                    shutil.copy2(review_file, folder / f"{person}_E2E05_hybrid_long.mp4")
                else:
                    results[person]["review_error"] = review.returncode
            print(f"{person} suite finished, exit {suite.returncode}", flush=True)
        except Exception as exc:
            results[person] = {"error": str(exc)}
            print(f"{person} failed: {exc}", flush=True)
        finally:
            for process in reversed(processes):
                stop(process)
            for log in logs:
                log.close()
            (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if any("error" in r or r.get("suite_exit", 0) for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
