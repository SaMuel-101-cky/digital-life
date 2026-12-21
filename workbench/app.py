"""Local controller for the LiveTalking experiment page."""
import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import wave
from urllib.request import urlopen
from uuid import uuid4

from aiohttp import web
import cv2
from dotenv import dotenv_values
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "LiveTalking/web"
MODELS = ROOT / "local_models"
DEMO_ASSETS = ROOT / "outputs/e2e05_liveportrait_cosyvoice2/20261215/assets"
DEMO_TEXTS = ROOT / "outputs/e2e_musetalk_cosyvoice2/20261214"
PRESETS = {
    "MuseTalk 实时优化": ("musetalk_realtime", "cosyvoice"),
    "融合方案": ("fusion", "cosyvoice"),
    "E2E-01": ("wav2lip", "edgetts"),
    "E2E-02": ("wav2lip", "cosyvoice"),
    "E2E-03": ("musetalk", "cosyvoice"),
    "E2E-04": ("musetalk", "gpt-sovits"),
    "E2E-05": ("liveportrait", "cosyvoice"),
    "E2E-06": ("echomimic_v2", "cosyvoice"),
    "E2E-07": ("musetalk", "openvoice"),
}


def python_for(name):
    directory = MODELS / "envs" / name
    for path in (directory / "python.exe", directory / "Scripts/python.exe"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"无法找到 {name} 的 Python 环境")


def free_ports(count):
    listeners = [socket.socket() for _ in range(count)]
    try:
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
        return [listener.getsockname()[1] for listener in listeners]
    finally:
        for listener in listeners:
            listener.close()


def portrait_image(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码照片")
    h, w = image.shape[:2]
    scale = min(512 / max(h, w), 1)
    return cv2.resize(image, (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)),
                      interpolation=cv2.INTER_AREA)


def geometry(image, manual, portrait, muse_python):
    h, w = image.shape[:2]
    if manual:
        values = [int(v) for v in manual.replace(",", " ").split()]
        if len(values) != 8:
            raise ValueError("手动定位需要 8 个整数")
        box, mouth = values[:4], values[4:]
    else:
        detection = subprocess.run([str(muse_python), "-B", str(ROOT / "workbench/detect_face.py"),
                                    str(portrait)], capture_output=True, text=True, timeout=20,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if detection.returncode:
            raise RuntimeError("人脸检测无法启动，请检查 MuseTalk 环境或填写手动定位参数")
        faces = json.loads(detection.stdout)
        if len(faces) != 1:
            raise ValueError("自动定位需要检测到一张正脸，请填写手动定位参数")
        x, y, fw, fh = map(int, faces[0])
        box = [max(0, x), max(0, y + int(.12 * fh)), min(w, x + fw), min(h, y + int(1.05 * fh))]
        mouth = [x + fw // 2, y + int(.76 * fh), int(.34 * fw), int(.22 * fh)]
    x1, y1, x2, y2 = box
    cx, cy, rx, ry = mouth
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and rx > 0 and ry > 0
            and x1 <= cx - rx < cx + rx <= x2 and y1 <= cy - ry < cy + ry <= y2):
        raise ValueError("脸部裁剪框需位于照片内，并完整覆盖嘴周区域")
    return box, mouth


class Controller:
    def __init__(self, ffmpeg, musetalk_python):
        self.ffmpeg = ffmpeg
        self.muse_python = musetalk_python
        self.children = []
        self.state = {"phase": "idle"}
        self.job = None
        self.folder = None
        self.gpu_peak = None
        self.gpu_used = None
        self.gpu_utilization = None

    def stop(self):
        for child in reversed(self.children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        self.children.clear()

    def launch(self, name, python, args, health=None, cwd=ROOT, env=None):
        self.state = {"phase": "starting", "stage": name}
        with (self.folder / (name + ".log")).open("wb") as output:
            proc = subprocess.Popen([str(python), "-u", "-B", *map(str, args)], cwd=cwd,
                                    env=env, stdout=output, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.children.append(proc)
        deadline = time.monotonic() + 300
        if name == "sun_cache":
            deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            code = proc.poll()
            if code is not None:
                if health is None and code == 0:
                    return
                raise RuntimeError(f"{name} 已退出，状态码 {code}，请查看 {self.folder.name}/{name}.log")
            if health:
                try:
                    with urlopen(health, timeout=2) as response:
                        if response.status == 200:
                            return
                except OSError:
                    pass
            time.sleep(1)
        raise TimeoutError(f"{name} 启动超时")

    def launch_realtime(self, live_python, env, llm, preset, portrait=None, reference=None, transcript_file=None):
        branch = Path(os.environ.get("LIVETALKING_REALTIME_WORKTREE") or ROOT)
        if not (branch / "realtime/muse.py").is_file():
            raise ValueError("请配置 LIVETALKING_REALTIME_WORKTREE 指向实时优化工作区")
        env = dict(env, CHAT_BUFFER_MS="900")
        voice_port, app_port = free_ports(2)
        voice_url = f"http://127.0.0.1:{voice_port}"
        origin = f"http://127.0.0.1:{app_port}"
        avatar = "musetalk_sun_v1"
        prepare = ["-m", "workbench.prepare_realtime", branch, self.ffmpeg]
        reference_options = []
        if portrait:
            digest = sha256(portrait.read_bytes() + reference.read_bytes()).hexdigest()[:16]
            avatar = f"musetalk_custom_v1_{digest}"
            prepare += ["--portrait", portrait, "--voice", reference, "--avatar", avatar]
            reference_options = ["--mode", "zero-shot", "--prompt-text-file", transcript_file]
        self.launch("sun_cache", live_python, prepare, env=env)
        voice = ROOT / "LiveTalking/data/avatars" / avatar / "voice.wav"
        self.launch("cosyvoice_realtime", python_for("cosyvoice"),
                    ["-m", "integrations.cosyvoice.server", "--local-root", ROOT, "--port", voice_port,
                     "--prompt-wav", voice, "--cache-voice", "--fp16", "--token-graph",
                     "--chunk-policy", "steady", "--flow-steps", "6", *reference_options],
                    voice_url + "/health", cwd=branch, env=env)
        self.launch("musetalk_realtime", live_python,
                    ["-m", "workbench.realtime_runner", branch, "--port", app_port, "--tts-port", voice_port,
                     "--avatar", avatar, "--model", llm], origin + "/experiment/capabilities", env=env)
        self.state = {"phase": "ready", "origin": origin, "preset": preset, "tts": "cosyvoice",
                      "motion_source": "自定义人像动作底图" if portrait else "官方 sun"}

    def start(self, preset, tts_override, photo, audio, transcript, manual):
        self.stop()
        self.gpu_peak = None
        self.folder = ROOT / "outputs/experiment_runs" / uuid4().hex
        self.folder.mkdir(parents=True)
        model, tts = PRESETS[preset]
        tts = tts_override or tts
        try:
            live_python = python_for("livetalking")
            config = {**dotenv_values(ROOT / "eval/e2e/.env", encoding="utf-8-sig"),
                      **dotenv_values(ROOT / "eval/.env", encoding="utf-8-sig")}
            key = os.environ.get("E2E_API_KEY") or config.get("E2E_API_KEY")
            base = os.environ.get("E2E_BASE_URL") or config.get("E2E_BASE_URL")
            llm = os.environ.get("E2E_MODEL") or config.get("E2E_MODEL")
            if not (key and base and llm):
                raise ValueError("请先配置 eval/.env 的 E2E_API_KEY、E2E_BASE_URL 和 E2E_MODEL")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", LIVETALKING_BIND_HOST="127.0.0.1",
                       **{"aliyun-apikey": key, "base-url": base})
            env["PATH"] = str(self.ffmpeg.parent) + os.pathsep + env.get("PATH", "")
            env["CIVAL_E2E_RUN_DIR"] = str(self.folder)
            env["CIVAL_E2E_REQUEST_ID"] = "experiment"
            if model == "musetalk_realtime" and not photo:
                self.launch_realtime(live_python, env, llm, preset)
                return
            image = portrait_image(photo)
            portrait = self.folder / "portrait.png"
            if not cv2.imwrite(str(portrait), image):
                raise OSError("无法保存照片")
            if tts != "edgetts" and (not audio or not transcript):
                raise ValueError("请上传参考录音并填写逐字稿")
            wav = self.folder / "reference.wav"
            transcript_file = self.folder / "transcript.txt"
            if audio:
                source = self.folder / "reference.upload"
                source.write_bytes(audio)
                result = subprocess.run([str(self.ffmpeg), "-nostdin", "-v", "error", "-i", str(source),
                                         "-t", "21", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
                                        capture_output=True, timeout=30)
                if result.returncode or not wav.exists() or wav.stat().st_size < 3244:
                    raise ValueError("参考录音无法解码或过短")
                with wave.open(str(wav), "rb") as normalized:
                    if normalized.getnframes() > 320000:
                        raise ValueError("请使用不超过 20 秒的参考录音及其对应逐字稿")
                transcript_file.write_text(transcript, encoding="utf-8")
            if model == "musetalk_realtime":
                self.launch_realtime(live_python, env, llm, preset, portrait, wav, transcript_file)
                return
            voice_port, worker_port, fusion_port, app_port = free_ports(4)
            voice_url = f"http://127.0.0.1:{voice_port}"
            if tts == "cosyvoice":
                self.launch("cosyvoice", python_for("cosyvoice"),
                            ["-m", "integrations.cosyvoice.server", "--port", voice_port, "--mode", "zero-shot",
                             "--prompt-wav", wav, "--prompt-text-file", transcript_file], voice_url + "/health", env=env)
            elif tts == "openvoice":
                self.launch("openvoice", python_for("openvoice"),
                            ["-m", "integrations.openvoice.server", "--port", voice_port, "--reference", wav], voice_url + "/health", env=env)
            elif tts == "gpt-sovits":
                repo = MODELS / "repos/tts/GPT-SoVITS"
                self.launch("gpt-sovits", python_for("gsv"),
                            ["api_v2.py", "-a", "127.0.0.1", "-p", voice_port], voice_url + "/docs", cwd=repo, env=env)
            transport_tts = "cosyvoice" if tts == "openvoice" else tts
            avatar = "experiment_" + self.folder.name
            if model in ("fusion", "liveportrait", "echomimic_v2"):
                if model == "fusion":
                    box, mouth = geometry(image, manual, portrait, self.muse_python)
                    self.launch("fusion", self.muse_python,
                                ["-m", "integrations.musetalk.server", "--repo", MODELS / "repos/avatar_animation/MuseTalk",
                                 "--port", fusion_port, "--box", *box, "--mouth", *mouth, "--feather", ".2",
                                 "--ffmpeg", self.ffmpeg], f"http://127.0.0.1:{fusion_port}/health", env=env)
                if model == "echomimic_v2":
                    self.launch("video", python_for("echomimicv2"),
                                ["-m", "integrations.echomimic.worker", "--portrait", portrait, "--port", worker_port],
                                f"http://127.0.0.1:{worker_port}/health", env=env)
                else:
                    args = ["-m", "integrations.liveportrait.worker", "--portrait", portrait, "--port", worker_port,
                            "--renderer", "torch", "--eye-lock", "--pose-weight", ".35"]
                    if model == "fusion":
                        args += ["--fusion-url", f"http://127.0.0.1:{fusion_port}"]
                    self.launch("video", python_for("liveportrait"), args,
                                f"http://127.0.0.1:{worker_port}/health", env=env)
                launch = ["-m", "integrations.liveportrait.launcher", "--portrait", portrait, "--worker-port", worker_port,
                          "--tts", transport_tts, "--tts-server", voice_url]
                model = "liveportrait" if model == "fusion" else model
            else:
                self.launch("avatar", live_python, [ROOT / "workbench/prepare_avatar.py", model, portrait, avatar],
                            cwd=ROOT / "LiveTalking", env=env)
                if transport_tts == "cosyvoice":
                    launch = ["-m", "integrations.cosyvoice.launcher", "--tts-server", voice_url]
                else:
                    launch = ["eval/e2e/launch_livetalking.py", "--livetalking", ROOT / "LiveTalking",
                              "--tts", tts, "--TTS_SERVER", voice_url]
            common = ["--model", model, "--avatar_id", avatar, "--transport", "webrtc", "--listenport",
                      app_port, "--llm_model", llm, "--batch_size", 4, "--max_session", 1]
            if model == "wav2lip":
                common += ["--modelres", 256]
            if tts == "gpt-sovits":
                common += ["--REF_FILE", wav, "--REF_TEXT", transcript]
            origin = f"http://127.0.0.1:{app_port}"
            self.launch("livetalking", live_python, launch + common,
                        origin + "/experiment/capabilities", env=env)
            self.state = {"phase": "ready", "origin": origin, "preset": preset, "tts": tts}
        except Exception as exc:
            self.stop()
            self.state = {"phase": "error", "error": str(exc)}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18014)
    local_ffmpeg = MODELS / "envs/ffmpeg/Library/bin/ffmpeg.exe"
    parser.add_argument("--ffmpeg", type=Path, default=local_ffmpeg if local_ffmpeg.is_file() else
                        Path(shutil.which("ffmpeg") or r"D:\HKUST\Fumage\ffmpeg-7.1-full_build\bin\ffmpeg.exe"))
    parser.add_argument("--musetalk-python", type=Path, default=Path(r"E:\conda_envs\musetalk\python.exe"))
    args = parser.parse_args()
    app = web.Application(client_max_size=24 * 1024 * 1024)
    controller = Controller(args.ffmpeg.resolve(), args.musetalk_python.resolve())
    lifecycle = asyncio.Lock()

    def same_origin(request):
        hosts = (f"127.0.0.1:{args.port}", f"localhost:{args.port}")
        return request.host in hosts and request.headers.get("Origin") == f"http://{request.host}"

    async def start(request):
        if not same_origin(request):
            return web.json_response({"error": "请从本机实验台提交"}, status=403)
        if lifecycle.locked() or (controller.job and not controller.job.done()):
            return web.json_response({"error": "正在启动链路"}, status=409)
        form = await request.post()
        preset = form.get("preset")
        override = form.get("tts", "")
        if preset not in PRESETS or override not in ("", "cosyvoice", "gpt-sovits", "openvoice", "edgetts"):
            return web.json_response({"error": "未知实验方案或语音服务"}, status=400)
        photo, audio = form.get("photo"), form.get("reference")
        transcript, manual = str(form.get("transcript", "")).strip(), str(form.get("geometry", "")).strip()
        demo = form.get("demo", "")
        if preset == "MuseTalk 实时优化" and override not in ("", "cosyvoice"):
            return web.json_response({"error": "实时优化方案使用分支的 CosyVoice2 音色缓存"}, status=400)
        if preset == "MuseTalk 实时优化" and form.get("realtime_source", "sun") == "sun":
            photo_bytes = audio_bytes = b""
        elif demo in ("P1", "P2"):
            try:
                photo_bytes = (DEMO_ASSETS / f"{demo}_portrait.png").read_bytes()
                audio_bytes = (DEMO_ASSETS / f"{demo}_reference.wav").read_bytes()
                transcript = (DEMO_TEXTS / f"{demo}_reference_text.txt").read_text(encoding="utf-8-sig").strip()
            except OSError:
                return web.json_response({"error": "本地示例素材不存在，请上传自己的素材"}, status=400)
        elif not isinstance(photo, web.FileField):
            return web.json_response({"error": "请上传人物照片"}, status=400)
        else:
            photo_bytes = photo.file.read(8 * 1024 * 1024 + 1)
            audio_bytes = audio.file.read(12 * 1024 * 1024 + 1) if isinstance(audio, web.FileField) else b""
        if len(photo_bytes) > 8 * 1024 * 1024 or len(audio_bytes) > 12 * 1024 * 1024 or len(transcript) > 4096:
            return web.json_response({"error": "素材或参考文本超出大小限制"}, status=400)
        async with lifecycle:
            if controller.job and not controller.job.done():
                return web.json_response({"error": "正在启动链路"}, status=409)
            controller.state = {"phase": "starting", "stage": "准备素材"}
            controller.job = asyncio.create_task(asyncio.to_thread(
                controller.start, preset, override, photo_bytes, audio_bytes, transcript, manual))
        return web.json_response(controller.state, status=202)

    async def state(request):
        data = dict(controller.state, gpu_peak_mib=controller.gpu_peak,
                    gpu_used_mib=controller.gpu_used, gpu_utilization=controller.gpu_utilization)
        if controller.folder and data.get("preset") == "MuseTalk 实时优化":
            try:
                rows = (controller.folder / "mouth_playback.jsonl").read_text(encoding="utf-8").splitlines()
                if rows:
                    data["last_mouth_playback"] = json.loads(rows[-1])
            except (OSError, ValueError):
                pass
        return web.json_response(data)

    async def monitor():
        while True:
            if controller.state["phase"] in ("starting", "ready"):
                try:
                    p = await asyncio.create_subprocess_exec("nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    stdout, _ = await p.communicate()
                    if p.returncode == 0:
                        memory, utilization = map(int, stdout.splitlines()[0].split(b","))
                        controller.gpu_peak = max(controller.gpu_peak or 0, memory)
                        controller.gpu_used = memory
                        controller.gpu_utilization = utilization
                except (OSError, ValueError, IndexError):
                    pass
            await asyncio.sleep(2)

    async def stop(request):
        if not same_origin(request):
            return web.json_response({"error": "请从本机实验台提交"}, status=403)
        async with lifecycle:
            if controller.job and not controller.job.done():
                return web.json_response({"error": "正在启动，请等启动完成"}, status=409)
            await asyncio.to_thread(controller.stop)
            controller.state = {"phase": "idle"}
        return web.json_response(controller.state)

    async def index(request):
        return web.FileResponse(WEB / "experiment.html")

    app.router.add_get("/", index)
    app.router.add_get("/experiment.html", index)
    app.router.add_get("/experiment.js", lambda r: web.FileResponse(WEB / "experiment.js"))
    app.router.add_get("/controller/state", state)
    app.router.add_post("/controller/start", start)
    app.router.add_post("/controller/stop", stop)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", args.port).start()
    print(f"LiveTalking experiment: http://127.0.0.1:{args.port}/experiment.html", flush=True)
    monitor_task = asyncio.create_task(monitor())
    try:
        await asyncio.Event().wait()
    finally:
        monitor_task.cancel()
        await runner.cleanup()
        if controller.job and not controller.job.done():
            await controller.job
        await asyncio.to_thread(controller.stop)


if __name__ == "__main__":
    asyncio.run(main())
