"""Measure concurrent PCM arrival and Windows -> WSL /frames on running realtime services."""
import sys, os, json, time, wave, uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root/"LiveTalking")]
os.environ["NO_PROXY"]="127.0.0.1"
from integrations.liveportrait.avatar import render_flash_slice
from integrations.avatar.render_service import wait_for_idle_renderer
out=root/"outputs/benchmarks/flashhead-pro-live"
voice="http://127.0.0.1:29931"
video="http://127.0.0.1:29932"
health=wait_for_idle_renderer(video,"flashhead_pro",root/"outputs/benchmarks/flashhead-pro-wsl/man-steps/input.png")
print(health)
length=health["settings"]["slice_len"]
message="人工智能就是让计算机模拟人类的学习、理解和推理能力，帮助我们高效处理信息和解决问题的一类技术。"
req=Request(voice+"/tts",data=json.dumps(dict(text=message)).encode(),headers={"Content-Type":"application/json"})
stream=uuid.uuid4().hex
def render(i,pcm):
    info=dict(_flash_stream=stream,_flash_sequence=i)
    raw=np.frombuffer(pcm,dtype="<i2").astype("f")/32768
    chunks=[SimpleNamespace(data=v,userdata=info) for v in np.pad(raw,(0,-len(raw)%640)).reshape(-1,320)]
    begin=time.perf_counter()-start
    frames=render_flash_slice(video,chunks,(512,512))
    return begin,time.perf_counter()-start,frames
parts=[]
jobs=[]
start=time.perf_counter()
with ThreadPoolExecutor(1) as pool,urlopen(req,timeout=120) as r:
    first=r.read(640)
    initial=time.perf_counter()-start
    while True:
        data=first+r.read(length*1280-len(first))
        first=b""
        if not data: break
        jobs.append((time.perf_counter()-start,pool.submit(render,len(parts),data)))
        parts.append(data)
    tts=time.perf_counter()-start
rows=[]
played=0
with (out/"frames.bgr").open("wb") as file:
    for received,job in jobs:
        begin,ready,frames=job.result()
        rows.append(dict(received=received,begin=begin,ready=ready,count=len(frames),start_needed=ready-played))
        played+=len(frames)/25
        for frame in frames: file.write(frame.tobytes())
with wave.open(str(out/"speech.wav"),"wb") as f:
    f.setparams((1,2,16000,0,"NONE",""));f.writeframes(b"".join(parts))
result=dict(first_pcm=initial,tts=tts,seconds=sum(map(len,parts))/32000,rows=rows)
print(result)
(out/"joint.json").write_text(json.dumps(result,indent=2))
