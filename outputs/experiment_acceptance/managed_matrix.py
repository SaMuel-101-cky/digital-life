import asyncio, json, os, subprocess, time
from pathlib import Path
from socket import socket
from urllib.request import urlopen
import aiohttp, numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration
from dotenv import dotenv_values

root = Path.cwd()
out = root / "outputs/experiment_acceptance"
assets = root / "outputs/e2e05_liveportrait_cosyvoice2/20261215/assets"
texts = root / "outputs/e2e_musetalk_cosyvoice2/20261214"
cfg = dotenv_values(root / "eval/.env")
env = dict(os.environ, **{"aliyun-apikey": cfg["E2E_API_KEY"], "base-url": cfg["E2E_BASE_URL"]})
def port():
    with socket() as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]
tts, app = port(), port()
origin = f"http://127.0.0.1:{app}"
tts_url = f"http://127.0.0.1:{tts}"
def launch(name, exe, args, health):
    log = (out / f"{name}.log").open("wb")
    with log:
        p = subprocess.Popen([str(root / f"local_models/envs/{exe}/python.exe"), "-B", *map(str,args)],
                             cwd=root, env=env, stdout=log, stderr=log)
    children.append(p)
    for _ in range(150):
        if p.poll() is not None:
            raise RuntimeError(f"{name} stopped; see log")
        try:
            urlopen(health, timeout=1).close()
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"{name} startup timeout")

async def check():
    rtc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    received = {"video": 0, "audible": 0}
    tasks=[]
    async def consume(track):
        while True:
            frame = await track.recv()
            if track.kind == "video":
                received["video"] += 1
            elif np.abs(frame.to_ndarray().astype(np.int32)).max() > 500:
                received["audible"] += 1
    @rtc.on("track")
    def on_track(track):
        tasks.append(asyncio.create_task(consume(track)))
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=75)) as http:
            for name in ("experiment.html","experiment.js"):
                async with http.get(origin + "/" + name) as r:
                    assert r.ok and len(await r.read()) > 100
            async with http.get(origin + "/experiment/capabilities") as r:
                assert (await r.json())["data"]["model"] == expected
            async def post(route, **kw):
                async with http.post(origin+route, **kw) as r:
                    data = await r.json()
                    assert r.ok and data.get("code",0)==0, data
                    return data
            for kind in ("video","audio"):
                rtc.addTransceiver(kind,direction="recvonly")
            await rtc.setLocalDescription(await rtc.createOffer())
            answer=await post("/offer",json={"sdp":rtc.localDescription.sdp,"type":"offer"})
            await rtc.setRemoteDescription(RTCSessionDescription(answer["sdp"],answer["type"]))
            sid=str(answer["sessionid"])
            form=aiohttp.FormData()
            form.add_field("sessionid",sid)
            form.add_field("file",(assets/"P1_reference.wav").read_bytes(),filename="reference.wav")
            form.add_field("transcript",(texts/"P1_reference_text.txt").read_text(encoding="utf-8-sig"))
            # Reference was loaded before startup.
            async with http.get(origin + "/sse",params={"sessionid":sid}) as events:
                await post("/human",json={"type":"chat","sessionid":sid,"request_id":"experiment-live-check",
                                          "text":"请只说一句：你好，欢迎来到实验台。"})
                async def reply():
                    async for line in events.content:
                        if line.startswith(b"data: "):
                            data=json.loads(line[6:])
                            if data.get("event")=="chat_error":
                                raise RuntimeError("Chat failed")
                            if data.get("event")=="chat_reply":
                                return data["text"]
                text=await asyncio.wait_for(reply(),40)
                assert text.strip()
                for _ in range(360):
                    if received["audible"]>3 and received["video"]>5:
                        break
                    await asyncio.sleep(.2)
                assert received["audible"]>3 and received["video"]>5, received
                await post("/interrupt_talk",json={"sessionid":sid})
                (out/f"managed_{preset}.json").write_text(json.dumps({"reply":text,**received},ensure_ascii=False),encoding="utf-8")
                print("WebRTC chat + reference upload + speech + video + interrupt passed", received)
    finally:
        for task in tasks: task.cancel()
        await rtc.close()
        await asyncio.gather(*tasks,return_exceptions=True)


async def run_managed(controller):
    global origin, expected, preset
    async with aiohttp.ClientSession() as http:
        for preset, expected in (("E2E-02","wav2lip"),("E2E-03","musetalk"),("E2E-04","musetalk"),("E2E-05","liveportrait"),("E2E-06","echomimic_v2"),("E2E-07","musetalk"),("E2E-01","wav2lip")):
            form = aiohttp.FormData()
            form.add_field("preset",preset)
            form.add_field("photo",(assets/"P1_portrait.png").read_bytes(),filename="portrait.png")
            form.add_field("reference",(assets/"P1_reference.wav").read_bytes(),filename="reference.wav")
            form.add_field("transcript",(texts/"P1_reference_text.txt").read_text(encoding="utf-8-sig"))
            async with http.post(controller+"/controller/start",data=form,headers={"Origin":controller}) as r:
                assert r.status == 202, await r.text()
            for _ in range(420):
                async with http.get(controller+"/controller/state") as r:
                    result=await r.json()
                if result["phase"] == "error":
                    print(f"{preset} startup failed: {result}", flush=True)
                    break
                if result["phase"] == "ready":
                    origin=result["origin"]
                    break
                await asyncio.sleep(1)
            else:
                raise RuntimeError("Managed startup timeout")
            try:
                await check()
            except Exception as exc:
                print(f"{preset} media failed: {exc!r}", flush=True)
        async with http.post(controller+"/controller/stop",headers={"Origin":controller}) as r:
            assert r.ok, await r.text()

children=[]
controller_port=port()
controller=f"http://127.0.0.1:{controller_port}"
try:
    launch("experiment_controller","livetalking",["run_experiment.py","--port",controller_port],controller+"/controller/state")
    asyncio.run(run_managed(controller))
finally:
    for p in reversed(children):
        p.terminate()
        p.wait(timeout=20)
