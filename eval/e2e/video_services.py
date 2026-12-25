"""Manage the local TTS and video workers for E2E-19..21."""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.parse import urlsplit
from urllib.request import urlopen


def input_paths(root, config, text_path):
    if not config.get("portrait") or not config.get("reference_audio"):
        raise ValueError("Set portrait and reference_audio for E2E-19..21")
    portrait = (root / config["portrait"]).resolve()
    audio = (root / config["reference_audio"]).resolve()
    if config.get("reference_text") is not None:
        transcript = text_path
        if not config["reference_text"].strip():
            raise ValueError("Reference text must not be empty")
    else:
        if not config.get("reference_text_file"):
            raise ValueError("Set reference_text or reference_text_file for E2E-19..21")
        transcript = (root / config["reference_text_file"]).resolve()
        if not transcript.is_file() or not transcript.read_text(encoding="utf-8-sig").strip():
            raise ValueError(f"Missing or empty reference text file: {transcript}")
    for label, path in (("portrait", portrait), ("reference audio", audio)):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty {label}: {path}")
    return portrait, audio, transcript


def service_commands(root, config, text_path):
    portrait, audio, transcript = input_paths(root, config, text_path)
    if config["tts"] != "cosyvoice3":
        raise ValueError("Managed video tests require cosyvoice3")
    url = urlsplit(config["tts_server"])
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port or url.path not in ("", "/"):
        raise ValueError("Managed TTS must use a local 127.0.0.1 HTTP port")
    tts = [str(root / "local_models/envs/cosyvoice3/python.exe"), "-B", "-m", "integrations.tts.server",
           "--tts", "cosyvoice3", "--port", str(url.port), "--reference", str(audio),
           "--transcript", str(transcript)]
    model = config["model"]
    if model in ("flashhead_lite", "flashhead_pro"):
        kind = model.removeprefix("flashhead_")
        video = [str(root / "local_models/envs/flashhead/python.exe"), "-B", "-m", "integrations.flashhead.worker",
                 "--model-type", kind, "--warmup"]
        if config.get("use_face_crop"):
            video += ["--use-face-crop", "--face-crop-output", str(text_path.with_name("face_crop.png"))]
    elif model == "ditto":
        video = [str(root / "local_models/envs/ditto/python.exe"), "-B", "-m", "integrations.ditto.worker",
                 "--warmup"]
    else:
        raise ValueError(f"Unsupported managed video model: {model}")
    video += ["--port", str(config["worker_port"]), "--portrait", str(portrait)]
    return (("tts", tts, url.port, "cosyvoice3"),
            ("video", video, int(config["worker_port"]), model))


def wait_ready(process, port, expected, portrait=None, timeout=600):
    started = time.monotonic()
    deadline = started + timeout
    next_report = started
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_report:
            print(f"[启动] {expected} 端口 {port}，等待就绪 {now-started:.0f}s", flush=True)
            next_report = now + 15
        if process.poll() is not None:
            raise RuntimeError(f"Service on port {port} exited with code {process.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                health = json.load(response)
            if health.get("ready") and health.get("model", health.get("mode")) == expected:
                if portrait is not None and Path(health.get("portrait", "")).resolve() != portrait:
                    raise RuntimeError(f"Video worker on port {port} has a different portrait")
                return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError(f"Service on port {port} did not become ready")


def stop_service(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def managed_services(root, config, folder, dry_run=False):
    text_path = folder / "reference.txt"
    services = service_commands(root, config, text_path)
    if dry_run:
        for name, command, _, _ in services:
            print(name, json.dumps(command, ensure_ascii=False))
        yield
        return
    # Check both ports before loading any models. Existing services are never stopped.
    for _, _, port, _ in services:
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"Port {port} is occupied; stop the existing service or use --use-existing-services") from exc
    folder.mkdir(parents=True, exist_ok=True)
    if config.get("reference_text") is not None:
        text_path.write_text(config["reference_text"].strip(), encoding="utf-8")
    portrait = (root / config["portrait"]).resolve()
    with ExitStack() as stack:
        for name, command, port, expected in services:
            log = stack.enter_context((folder / f"{name}.log").open("wb"))
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop_service, process)
            try:
                wait_ready(process, port, expected, portrait if name == "video" else None)
                print(f"[就绪] {expected} 端口 {port}", flush=True)
            except (RuntimeError, TimeoutError) as exc:
                raise RuntimeError(f"{exc}; see {folder / (name + '.log')}") from exc
        yield
