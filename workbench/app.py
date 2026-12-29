"""Local controller for the LiveTalking experiment page."""
import argparse
import asyncio
from io import BytesIO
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
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
LIVETALKING_WEB = ROOT / "LiveTalking/web"
MODELS = ROOT / "local_models"
CONTROLLER_VERSION = 12
DEMO_PACK = ROOT / "test_assets/video/man_and_woman"
LEGACY_DEMO_ASSETS = ROOT / "outputs/e2e/E2E-05/liveportrait-cosyvoice2/20261215/assets"
LEGACY_DEMO_TEXTS = ROOT / "outputs/e2e/E2E-03/musetalk-cosyvoice2/20261214"
DEMO_FILES = {
    "P1": (
        (DEMO_PACK / "man.png", LEGACY_DEMO_ASSETS / "P1_portrait.png"),
        (DEMO_PACK / "P1_man_reference_3-10.5s.wav", LEGACY_DEMO_ASSETS / "P1_reference.wav"),
        (DEMO_PACK / "P1_man_transcript.txt", LEGACY_DEMO_TEXTS / "P1_reference_text.txt"),
    ),
    "P2": (
        (DEMO_PACK / "woman.png", LEGACY_DEMO_ASSETS / "P2_portrait.png"),
        (DEMO_PACK / "P2_woman_reference_0-8s.wav", LEGACY_DEMO_ASSETS / "P2_reference.wav"),
        (DEMO_PACK / "P2_woman_transcript.txt", LEGACY_DEMO_TEXTS / "P2_reference_text.txt"),
    ),
}
PRESETS = {
    "MuseTalk 实时优化": ("musetalk_realtime", "cosyvoice"),
    "FlashHead Lite 实时优化": ("flashhead_lite_realtime", "cosyvoice3"),
    "融合方案": ("fusion", "cosyvoice"),
    "E2E-01": ("wav2lip", "edgetts"),
    "E2E-02": ("wav2lip", "cosyvoice"),
    "E2E-03": ("musetalk", "cosyvoice"),
    "E2E-04": ("musetalk", "gpt-sovits"),
    "E2E-05": ("liveportrait", "cosyvoice"),
    "E2E-06": ("echomimic_v2", "cosyvoice"),
    "E2E-07": ("musetalk", "openvoice"),
    "E2E-19": ("flashhead_lite", "cosyvoice3"),
    "E2E-19B": ("flashhead_lite_inhale", "cosyvoice3"),
    "E2E-20": ("flashhead_pro", "cosyvoice3"),
    "E2E-21": ("ditto", "cosyvoice3"),
}
PRESET_BY_PAIR = {pair: name for name, pair in PRESETS.items()}
VIDEO_MODELS = (
    "musetalk_realtime", "flashhead_lite_realtime", "fusion", "wav2lip", "musetalk", "liveportrait",
    "echomimic_v2", "flashhead_lite", "flashhead_lite_inhale", "flashhead_pro", "ditto",
)
TTS_MODELS = ("cosyvoice", "cosyvoice3", "gpt-sovits", "openvoice", "edgetts")
STAGE_LABELS = {
    "sun_cache": "准备实时优化人物动作与特征缓存",
    "cosyvoice_realtime": "启动 CosyVoice2 实时语音服务",
    "musetalk_realtime": "启动 MuseTalk 实时视频服务",
    "cosyvoice": "启动 CosyVoice2 语音克隆服务",
    "cosyvoice3": "启动 CosyVoice3 常规版语音克隆服务",
    "openvoice": "启动 OpenVoice V2 + MeloTTS 语音服务",
    "gpt-sovits": "启动 GPT-SoVITS 语音克隆服务",
    "fusion": "启动 MuseTalk 嘴型融合服务",
    "video": "启动视频驱动服务",
    "avatar": "预处理数字人头像特征",
    "livetalking": "启动 LiveTalking 交互网关",
}


def tail_log(folder, stage_key=None, max_lines=30, max_bytes=24576):
    if not folder or not folder.is_dir():
        return "", ""
    target = (folder / f"{stage_key}.log") if stage_key else None
    if not target or not target.is_file():
        logs = sorted(folder.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        target = logs[0] if logs else None
    if not target or not target.is_file():
        return "", ""
    try:
        with target.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            raw = fh.read()
        text = raw.decode("utf-8", errors="replace")
        if size > max_bytes and "\n" in text:
            text = text.split("\n", 1)[1]
        lines = []
        for raw_line in text.split("\n"):
            # Collapse carriage-return progress bar overwrites to their latest frame.
            parts = [part for part in raw_line.split("\r") if part.strip()]
            if parts:
                lines.append(parts[-1])
        return target.name, "\n".join(lines[-max_lines:])
    except OSError:
        return target.name, ""


def configured_llm():
    config = {**dotenv_values(ROOT / "eval/e2e/.env", encoding="utf-8-sig"),
              **dotenv_values(ROOT / "eval/.env", encoding="utf-8-sig")}
    return (os.environ.get("E2E_MODEL") or config.get("E2E_MODEL") or "").strip()


def resolve_demo_paths(demo):
    if demo not in DEMO_FILES:
        return None
    resolved = []
    for candidates in DEMO_FILES[demo]:
        found = next((p for p in candidates if p.is_file()), None)
        if not found:
            return None
        resolved.append(found)
    return tuple(resolved)


def demo_catalog():
    info = {}
    for demo in DEMO_FILES:
        paths = resolve_demo_paths(demo)
        if paths:
            _, _, text_path = paths
            try:
                transcript = text_path.read_text(encoding="utf-8-sig").strip()
            except OSError:
                transcript = ""
            info[demo] = {
                "available": True,
                "portrait_url": f"/controller/demo/{demo}/portrait",
                "audio_url": f"/controller/demo/{demo}/audio",
                "transcript": transcript,
            }
        else:
            info[demo] = {"available": False}
    return info


def python_for(name):
    directory = MODELS / "envs" / name
    for path in (directory / "python.exe", directory / "Scripts/python.exe"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"无法找到 {name} 的 Python 环境")


def liveportrait_python():
    for env_name in ("fasterliveportrait", "liveportrait"):
        try:
            return python_for(env_name)
        except FileNotFoundError:
            continue
    raise FileNotFoundError("无法找到 fasterliveportrait 或 liveportrait 的 Python 环境")


def default_musetalk_python():
    try:
        return python_for("musetalk")
    except FileNotFoundError:
        return Path(r"E:\conda_envs\musetalk\python.exe")


def free_ports(count):
    listeners = [socket.socket() for _ in range(count)]
    try:
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
        return [listener.getsockname()[1] for listener in listeners]
    finally:
        for listener in listeners:
            listener.close()


MATTE_MODEL = MODELS / "models/avatar_animation/modnet.onnx"
PHOTO_LIMIT = 8 * 1024 * 1024


def cutout_png(raw):
    if not raw or len(raw) > PHOTO_LIMIT:
        raise ValueError("请选择不超过 8 MB 的人物照片")
    try:
        with Image.open(BytesIO(raw)) as source:
            if min(source.size) < 32 or source.width * source.height > 40_000_000:
                raise ValueError("请使用短边至少 32 像素、总像素不超过 4000 万的照片")
            source.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            rgba = np.array(ImageOps.exif_transpose(source).convert("RGBA"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取人物照片，请使用 JPG 或 PNG") from exc
    # Ignore stray translucent pixels in ordinary phone exports.
    if np.mean(rgba[:, :, 3] < 16) < 0.01:
        if not MATTE_MODEL.is_file():
            raise ValueError("缺少 modnet.onnx，请按照实验台文档安装人像抠图模型")
        h, w = rgba.shape[:2]
        size = tuple(max(32, round(n * 16 / max(h, w)) * 32) for n in (w, h))
        blob = cv2.dnn.blobFromImage(rgba[:, :, :3], 1 / 127.5, size, (127.5,) * 3)
        net = cv2.dnn.readNetFromONNX(str(MATTE_MODEL))
        net.setInput(blob)
        alpha = cv2.resize(net.forward()[0, 0], (w, h), interpolation=cv2.INTER_LINEAR)
        rgba[:, :, 3] = np.rint(np.clip(alpha, 0, 1) * 255)
    if np.mean(rgba[:, :, 3] > 128) < 0.01:
        raise ValueError("未能分离人物，请换一张清晰的单人半身照")
    output = BytesIO()
    Image.fromarray(rgba).save(output, format="PNG")
    return output.getvalue()


def portrait_image(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码照片")
    h, w = image.shape[:2]
    scale = min(512 / max(h, w), 1)
    return cv2.resize(image, (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)),
                      interpolation=cv2.INTER_AREA)


def inhale_portrait(photo):
    # Only use a pre-generated face for an exact match to the original demo.
    for name, filename in (("P1", "man.png"), ("P2", "woman.png")):
        source = DEMO_PACK / filename
        if source.is_file() and photo == source.read_bytes():
            image = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)
            # The standard centered square would cut off the forehead.
            return image[:image.shape[1]], name
    return portrait_image(photo), "custom"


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
        if not faces:
            raise ValueError("自动定位未检测到正脸，请填写手动定位参数")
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
        self.cancel_requested = False
        self.gpu_peak = None
        self.gpu_used = None
        self.gpu_utilization = None

    def stop(self):
        self.cancel_requested = True
        for child in reversed(list(self.children)):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        self.children.clear()

    def launch(self, name, python, args, health=None, cwd=ROOT, env=None):
        if self.cancel_requested:
            raise RuntimeError("已取消启动")
        self.state = {**self.state, "phase": "starting", "stage": STAGE_LABELS.get(name, name), "stage_key": name}
        launch_env = dict(env) if env is not None else os.environ.copy()
        py_dir = Path(python).resolve().parent
        launch_env["PATH"] = os.pathsep.join((str(py_dir), str(py_dir / "Library/bin"), launch_env.get("PATH", "")))
        with (self.folder / (name + ".log")).open("wb") as output:
            proc = subprocess.Popen([str(python), "-u", "-B", *map(str, args)], cwd=cwd,
                                    env=launch_env, stdout=output, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.children.append(proc)
        deadline = time.monotonic() + 300
        if name == "sun_cache":
            deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if self.cancel_requested:
                raise RuntimeError("已取消启动")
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
        self.state = {"phase": "ready", "origin": origin, "preset": preset,
                      "video_model": "musetalk_realtime", "tts": "cosyvoice",
                      "motion_source": "自定义人像动作底图" if portrait else "官方 sun"}

    def start(self, preset, video_model, tts, photo, audio, transcript, manual, lite_start="standard"):
        self.stop()
        self.cancel_requested = False
        self.gpu_peak = None
        self.folder = ROOT / "outputs/workbench/runs" / uuid4().hex
        self.folder.mkdir(parents=True)
        inhale = video_model == "flashhead_lite_inhale"
        model = video_model
        lite_live = model == "flashhead_lite_realtime"
        if lite_live:
            model = "flashhead_lite"
        if inhale:
            model = "flashhead_lite"
        self.state = {"phase": "starting", "stage": "准备数字人素材", "preset": preset,
                      "video_model": video_model, "tts": tts}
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
            if lite_live:
                env["NO_PROXY"] = "localhost,127.0.0.1," + env.get("NO_PROXY", "")
                env["CIVAL_FLASH_PLAYBACK_BUFFER"] = "1"
                env["CIVAL_LITE_SHORT_START"] = "audio" if lite_start == "audio" else "standard"
            if inhale:
                image, motion_source = inhale_portrait(photo)
            else:
                image = portrait_image(photo)
            portrait = self.folder / "portrait.png"
            if not cv2.imwrite(str(portrait), image):
                raise OSError("无法保存照片")
            if tts in ("cosyvoice", "cosyvoice3", "gpt-sovits") and (not audio or not transcript):
                raise ValueError("当前语音克隆模块需要上传参考录音并填写对应参考文字")
            if tts == "openvoice" and not audio:
                raise ValueError("OpenVoice V2 + MeloTTS 需要上传参考录音")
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
            fusion_geometry = geometry(image, manual, portrait, self.muse_python) if model == "fusion" else None
            voice_port, worker_port, fusion_port, app_port = free_ports(4)
            voice_url = f"http://127.0.0.1:{voice_port}"
            if tts == "cosyvoice":
                self.launch("cosyvoice", python_for("cosyvoice"),
                            ["-m", "integrations.cosyvoice.server", "--port", voice_port, "--mode", "zero-shot",
                             "--prompt-wav", wav, "--prompt-text-file", transcript_file], voice_url + "/health", env=env)
            elif tts == "cosyvoice3":
                self.launch("cosyvoice3", python_for("cosyvoice3"),
                            ["-m", "integrations.tts.server", "--tts", "cosyvoice3", "--local-root", ROOT,
                             "--port", voice_port, "--reference", wav, "--transcript", transcript_file,
                             *(["--realtime"] if lite_live else [])],
                            voice_url + "/health", env=env)
            elif tts == "openvoice":
                self.launch("openvoice", python_for("openvoice"),
                            ["-m", "integrations.openvoice.server", "--port", voice_port, "--reference", wav], voice_url + "/health", env=env)
            elif tts == "gpt-sovits":
                repo = MODELS / "repos/tts/GPT-SoVITS"
                self.launch("gpt-sovits", python_for("gsv"),
                            ["api_v2.py", "-a", "127.0.0.1", "-p", voice_port], voice_url + "/docs", cwd=repo, env=env)
            transport_tts = "cosyvoice" if tts in ("openvoice", "cosyvoice3") else tts
            avatar = "experiment_" + self.folder.name
            if model in ("fusion", "liveportrait", "echomimic_v2", "flashhead_lite", "flashhead_pro", "ditto"):
                if model == "fusion":
                    box, mouth = fusion_geometry
                    self.launch("fusion", self.muse_python,
                                ["-m", "integrations.musetalk.server", "--repo", MODELS / "repos/avatar_animation/MuseTalk",
                                 "--port", fusion_port, "--box", *box, "--mouth", *mouth, "--feather", ".2",
                                 "--ffmpeg", self.ffmpeg], f"http://127.0.0.1:{fusion_port}/health", env=env)
                if model == "echomimic_v2":
                    self.launch("video", python_for("echomimicv2"),
                                ["-m", "integrations.echomimic.worker", "--portrait", portrait, "--port", worker_port],
                                f"http://127.0.0.1:{worker_port}/health", env=env)
                elif model in ("flashhead_lite", "flashhead_pro"):
                    model_type = "lite" if model == "flashhead_lite" else "pro"
                    self.launch("video", python_for("flashhead"),
                                ["-m", "integrations.flashhead.worker", "--local-root", ROOT,
                                 "--portrait", portrait, "--model-type", model_type, "--port", worker_port,
                                 *(["--lite-realtime"] if lite_live else [])],
                                f"http://127.0.0.1:{worker_port}/health", env=env)
                elif model == "ditto":
                    self.launch("video", python_for("ditto"),
                                ["-m", "integrations.ditto.worker", "--local-root", ROOT,
                                 "--portrait", portrait, "--port", worker_port],
                                f"http://127.0.0.1:{worker_port}/health", env=env)
                else:
                    args = ["-m", "integrations.liveportrait.worker", "--portrait", portrait, "--port", worker_port,
                            "--renderer", "torch", "--eye-lock", "--pose-weight", ".35"]
                    if model == "fusion":
                        args += ["--fusion-url", f"http://127.0.0.1:{fusion_port}"]
                    self.launch("video", liveportrait_python(), args,
                                f"http://127.0.0.1:{worker_port}/health", env=env)
                launch = ["-m", "integrations.liveportrait.launcher", "--portrait", portrait, "--worker-port", worker_port,
                          "--tts", transport_tts, "--tts-server", voice_url]
                if lite_live:
                    launch += ["--smooth-chat"]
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
            env.pop("FLASHHEAD_INHALE", None)
            if inhale:
                env["FLASHHEAD_INHALE"] = motion_source
            self.launch("livetalking", live_python, launch + common,
                        origin + "/experiment/capabilities", env=env)
            self.state = {"phase": "ready", "origin": origin, "preset": preset,
                          "video_model": video_model, "tts": tts}
        except Exception as exc:
            cancelled = self.cancel_requested
            self.stop()
            self.state = {"phase": "idle"} if cancelled else {"phase": "error", "error": str(exc),
                                                              "stage_key": self.state.get("stage_key")}


def sync_livetalking_web():
    if not LIVETALKING_WEB.is_dir():
        return
    for name in ("experiment.html", "experiment.js"):
        src = WEB / name
        dst = LIVETALKING_WEB / name
        if not src.is_file():
            continue
        try:
            data = src.read_bytes()
            if not dst.is_file() or dst.read_bytes() != data:
                dst.write_bytes(data)
        except OSError:
            pass


async def main():
    sync_livetalking_web()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18014)
    local_ffmpeg = MODELS / "envs/ffmpeg/Library/bin/ffmpeg.exe"
    parser.add_argument("--ffmpeg", type=Path, default=local_ffmpeg if local_ffmpeg.is_file() else
                        Path(shutil.which("ffmpeg") or r"D:\HKUST\Fumage\ffmpeg-7.1-full_build\bin\ffmpeg.exe"))
    parser.add_argument("--musetalk-python", type=Path, default=default_musetalk_python())
    args = parser.parse_args()
    app = web.Application(client_max_size=24 * 1024 * 1024)
    controller = Controller(args.ffmpeg.resolve(), args.musetalk_python.resolve())
    lifecycle = asyncio.Lock()
    shutdown_event = asyncio.Event()

    def same_origin(request):
        hosts = (f"127.0.0.1:{args.port}", f"localhost:{args.port}")
        return request.host in hosts and request.headers.get("Origin") == f"http://{request.host}"

    matte_lock = asyncio.Lock()

    async def cutout(request):
        if not same_origin(request):
            raise web.HTTPForbidden()
        form = await request.post()
        photo = form.get("photo")
        demo = str(form.get("demo", ""))
        paths = resolve_demo_paths(demo) if demo in ("P1", "P2") else None
        try:
            async with matte_lock:
                if paths:
                    raw = paths[0].read_bytes()
                elif isinstance(photo, web.FileField):
                    raw = photo.file.read(PHOTO_LIMIT + 1)
                else:
                    raise ValueError("请先选择人物照片")
                png = await asyncio.to_thread(cutout_png, raw)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except (OSError, cv2.error):
            return web.json_response({"error": "本地抠图失败，请检查照片和 MODNet 模型"}, status=500)
        return web.Response(body=png, content_type="image/png", headers={"Cache-Control": "no-store"})

    async def start(request):
        if not same_origin(request):
            return web.json_response({"error": "请从本机实验台提交"}, status=403)
        if lifecycle.locked() or (controller.job and not controller.job.done()):
            return web.json_response({"error": "正在启动链路"}, status=409)
        form = await request.post()
        preset = str(form.get("preset", "")).strip()
        video_model = str(form.get("video_model", "")).strip()
        tts_model = str(form.get("tts_model") or form.get("tts") or "").strip()
        if video_model:
            if video_model not in VIDEO_MODELS:
                return web.json_response({"error": "未知视频驱动模块"}, status=400)
            if tts_model:
                if tts_model not in TTS_MODELS:
                    return web.json_response({"error": "未知语音服务模块"}, status=400)
            elif preset in PRESETS:
                tts_model = PRESETS[preset][1]
            else:
                return web.json_response({"error": "请选择 TTS 与声音克隆模块"}, status=400)
            preset = PRESET_BY_PAIR.get((video_model, tts_model), "自定义组合")
        else:
            if preset not in PRESETS or tts_model not in ("", *TTS_MODELS):
                return web.json_response({"error": "未知实验方案或语音服务"}, status=400)
            video_model, default_tts = PRESETS[preset]
            tts_model = tts_model or default_tts
        photo, audio = form.get("photo"), form.get("reference")
        transcript, manual = str(form.get("transcript", "")).strip(), str(form.get("geometry", "")).strip()
        demo = str(form.get("demo", "")).strip()
        if video_model == "flashhead_lite_realtime" and tts_model != "cosyvoice3":
            return web.json_response({"error": "FlashHead Lite 实时优化固定使用 CosyVoice3"}, status=400)
        if video_model == "flashhead_lite_inhale" and tts_model != "cosyvoice3":
            return web.json_response({"error": "FlashHead Lite 吸气打断版使用 CosyVoice3"}, status=400)
        if video_model == "musetalk_realtime" and tts_model != "cosyvoice":
            return web.json_response({"error": "MuseTalk 实时优化链路固定使用分支的 CosyVoice2 音色缓存"}, status=400)
        if video_model == "musetalk_realtime" and form.get("realtime_source", "sun") == "sun" and not demo and not isinstance(photo, web.FileField):
            photo_bytes = audio_bytes = b""
        elif demo in ("P1", "P2"):
            paths = resolve_demo_paths(demo)
            if not paths:
                return web.json_response({"error": "本地示例素材不存在，请上传自己的素材"}, status=400)
            portrait_path, audio_path, text_path = paths
            try:
                # A composed portrait keeps the demo voice and transcript.
                photo_bytes = photo.file.read(PHOTO_LIMIT + 1) if isinstance(photo, web.FileField) else portrait_path.read_bytes()
                audio_bytes = audio_path.read_bytes()
                transcript = text_path.read_text(encoding="utf-8-sig").strip()
            except OSError:
                return web.json_response({"error": "本地示例素材读取失败，请上传自己的素材"}, status=400)
        elif not isinstance(photo, web.FileField):
            return web.json_response({"error": "请上传人物照片或选择内置示例"}, status=400)
        else:
            photo_bytes = photo.file.read(PHOTO_LIMIT + 1)
            audio_bytes = audio.file.read(12 * 1024 * 1024 + 1) if isinstance(audio, web.FileField) else b""
        if len(photo_bytes) > PHOTO_LIMIT or len(audio_bytes) > 12 * 1024 * 1024 or len(transcript) > 4096:
            return web.json_response({"error": "素材或参考文本超出大小限制"}, status=400)
        async with lifecycle:
            if controller.job and not controller.job.done():
                return web.json_response({"error": "正在启动链路"}, status=409)
            controller.state = {"phase": "starting", "stage": "准备数字人素材", "preset": preset,
                                "video_model": video_model, "tts": tts_model}
            controller.job = asyncio.create_task(asyncio.to_thread(
                controller.start, preset, video_model, tts_model, photo_bytes, audio_bytes, transcript, manual,
                form.get("lite_start", "standard")))
        return web.json_response(controller.state, status=202)

    async def state(request):
        log_name, log_tail = tail_log(controller.folder, controller.state.get("stage_key"))
        data = dict(controller.state, controller_version=CONTROLLER_VERSION,
                    configured_llm=configured_llm(), demos=demo_catalog(),
                    log_file=log_name, log_tail=log_tail,
                    run_dir=controller.folder.name if controller.folder else "",
                    gpu_peak_mib=controller.gpu_peak, gpu_used_mib=controller.gpu_used,
                    gpu_utilization=controller.gpu_utilization)
        if controller.folder and (data.get("video_model") == "musetalk_realtime" or data.get("preset") == "MuseTalk 实时优化"):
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
            await asyncio.to_thread(controller.stop)
            if controller.job and not controller.job.done():
                try:
                    await asyncio.wait_for(controller.job, timeout=15)
                except asyncio.TimeoutError:
                    pass
            controller.state = {"phase": "idle"}
        return web.json_response(controller.state)

    async def demo_file(request):
        demo = request.match_info["demo"]
        kind = request.match_info["kind"]
        paths = resolve_demo_paths(demo)
        if not paths or kind not in ("portrait", "audio"):
            raise web.HTTPNotFound()
        return web.FileResponse(paths[0] if kind == "portrait" else paths[1])

    async def shutdown(request):
        if not same_origin(request):
            return web.json_response({"error": "请从本机实验台提交"}, status=403)
        async with lifecycle:
            if controller.job and not controller.job.done():
                return web.json_response({"error": "正在启动，请等启动完成"}, status=409)
            await asyncio.to_thread(controller.stop)
            controller.state = {"phase": "idle"}
        shutdown_event.set()
        return web.json_response({"status": "shutting_down"})

    def no_cache_file(path):
        return web.FileResponse(path, headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        })

    async def index(request):
        return no_cache_file(WEB / "experiment.html")

    app.router.add_get("/", index)
    app.router.add_get("/experiment.html", index)
    app.router.add_get("/experiment.js", lambda r: no_cache_file(WEB / "experiment.js"))
    app.router.add_get("/controller/state", state)
    app.router.add_get("/controller/demo/{demo}/{kind}", demo_file)
    app.router.add_post("/controller/cutout", cutout)
    app.router.add_post("/controller/start", start)
    app.router.add_post("/controller/stop", stop)
    app.router.add_post("/controller/shutdown", shutdown)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", args.port).start()
    print(f"LiveTalking experiment: http://127.0.0.1:{args.port}/experiment.html", flush=True)
    monitor_task = asyncio.create_task(monitor())
    try:
        await shutdown_event.wait()
    finally:
        monitor_task.cancel()
        await runner.cleanup()
        if controller.job and not controller.job.done():
            await controller.job
        await asyncio.to_thread(controller.stop)


if __name__ == "__main__":
    asyncio.run(main())
