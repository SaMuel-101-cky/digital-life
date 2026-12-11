"""Run the RTX 4090 avatar suite from the activated LiveTalking environment."""
import argparse
import asyncio
import csv
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HOME_DIR = Path(__file__).resolve().parent
AI = Path(r"E:\AI")
ENVS = Path(r"E:\conda_envs")

async def wav_trial(wav):
    from aiohttp import ClientSession, ClientTimeout, FormData
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    import numpy as np

    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pc.addTransceiver("audio", direction="recvonly")
    pc.addTransceiver("video", direction="recvonly")
    loop = asyncio.get_running_loop()
    ready, heard = loop.create_future(), loop.create_future()
    state = {"sent": None, "video_frames": 0}

    async def receive(track):
        while True:
            frame = await track.recv()
            if track.kind == "video":
                state["video_frames"] += 1
                continue
            if not ready.done():
                ready.set_result(None)
            if state["sent"] is not None and not heard.done():
                pcm = frame.to_ndarray().astype(np.float64)
                if np.sqrt(np.mean(pcm ** 2)) >= 262:
                    heard.set_result(loop.time())
    tasks = []
    @pc.on("track")
    def on_track(track):
        tasks.append(asyncio.create_task(receive(track)))

    try:
        async with ClientSession(base_url="http://127.0.0.1:8010",
                                 timeout=ClientTimeout(total=40)) as client:
            await pc.setLocalDescription(await pc.createOffer())
            async with client.post("/offer", json={
                "sdp": pc.localDescription.sdp, "type": pc.localDescription.type,
                "avatar": "wav2lip256_avatar1"
            }) as response:
                response.raise_for_status()
                answer = await response.json()
            await pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], answer["type"]))
            await asyncio.wait_for(ready, 30)
            with wav.open("rb") as handle:
                form = FormData()
                form.add_field("sessionid", str(answer["sessionid"]))
                form.add_field("file", handle, filename=wav.name, content_type="audio/wav")
                state["sent"] = loop.time()
                async with client.post("/humanaudio", data=form) as response:
                    response.raise_for_status()
                    reply = await response.json()
                    if reply.get("code") != 0:
                        raise RuntimeError(str(reply))
            ack = loop.time()
            first = await asyncio.wait_for(heard, 30)
            await asyncio.sleep(0.5)
            return round((ack - state["sent"]) * 1000, 1), round((first - state["sent"]) * 1000, 1), state["video_frames"]
    finally:
        for task in tasks:
            task.cancel()
        await pc.close()
        await asyncio.gather(*tasks, return_exceptions=True)

def run_wav(root, count):
    from urllib.request import urlopen
    from urllib.error import URLError

    url = "http://127.0.0.1:8010/"
    def listening():
        try:
            with urlopen(url, timeout=1):
                return True
        except URLError:
            return False
    if listening():
        raise RuntimeError("Port 8010 already serves a page. Stop the existing LiveTalking first.")
    wav = HOME_DIR / "inputs" / "speech.wav"
    if not wav.is_file():
        raise FileNotFoundError(wav)
    case_dir = root / "M4090-01"
    case_dir.mkdir()
    with (case_dir / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [sys.executable, "-u", "app.py", "--transport", "webrtc", "--model", "wav2lip",
             "--avatar_id", "wav2lip256_avatar1", "--listenport", "8010"],
            cwd=AI / "LiveTalking", stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 120
            while not listening():
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("LiveTalking did not start. See server.log")
                time.sleep(1)
            failures = 0
            with (case_dir / "realtime.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(["case", "trial", "status", "http_ack_ms",
                                 "upload_to_first_audio_ms", "decoded_video_frames", "error"])
                for trial in range(1, count + 1):
                    try:
                        measures = asyncio.run(wav_trial(wav))
                        writer.writerow(["M4090-01", trial, "ok", *measures, ""])
                    except Exception as error:
                        failures += 1
                        writer.writerow(["M4090-01", trial, "failed", "", "", "", repr(error)])
                    handle.flush()
            return "failed" if failures else "ok"
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=15)

def run_offline(case, root, count):
    jobs = {"02": ("MuseTalk", "musetalk", "speech.wav"),
            "03": ("LivePortrait", "liveportrait", "driving.mp4"),
            "09": ("SadTalker", "sadtalker", "speech.wav")}
    repo_name, env_name, driving = jobs[case]
    conda = os.environ.get("CONDA_EXE")
    if not conda:
        raise RuntimeError("Activate the existing LiveTalking Conda environment first.")
    interpreter = ENVS / env_name / "python.exe"
    repo = AI / repo_name
    for required in (interpreter, repo, HOME_DIR / "avatar_bench_4090.py"):
        if not required.exists():
            raise FileNotFoundError(required)
    cmd = [conda, "run", "--no-capture-output", "-p", str(interpreter.parent),
           "python", str(HOME_DIR / "avatar_bench_4090.py"), case,
           "--repo", str(repo), "--source", str(HOME_DIR / "inputs" / "portrait.png"),
           "--drive", str(HOME_DIR / "inputs" / driving), "--runs", str(count), "--out", str(root)]
    with (root / f"M4090-{case}-launcher.log").open("wb") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return "ok" if result.returncode == 0 else "failed"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cases", nargs="+", choices=["01", "02", "03", "09"],
                        default=["01", "03", "09", "02"])
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    root = HOME_DIR / "results4090" / datetime.now().strftime("suite-%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    with (root / "suite_status.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "status", "detail"])
        for case in args.cases:
            print(f"Running M4090-{case}...", flush=True)
            detail = ""
            try:
                status = run_wav(root, args.runs) if case == "01" else run_offline(case, root, args.runs)
            except Exception as error:
                status, detail = "blocked", str(error)
            writer.writerow([f"M4090-{case}", status, detail])
            handle.flush()
            print(f"M4090-{case}: {status}", flush=True)
    print(root)

if __name__ == "__main__":
    main()

