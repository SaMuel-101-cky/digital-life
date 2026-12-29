"""Measure concurrent PCM arrival and Lite /frames on running realtime services."""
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
import subprocess, socket, contextlib
folder=root/"outputs/e2e/E2E-19/workbench-debug"
folder.mkdir(exist_ok=True,parents=True)
def launch(stack,env,module,options):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    log=stack.enter_context((folder/(env+".log")).open("wb"))
    proc=subprocess.Popen([str(root/f"local_models/envs/{env}/python.exe"),"-B","-u","-m",module,"--port",str(port),*options],cwd=root,stdout=log,stderr=log)
    stack.callback(proc.wait)
    stack.callback(proc.terminate)
    return proc,f"http://127.0.0.1:{port}"

def run(out):
    out.mkdir(exist_ok=True)
    health=wait_for_idle_renderer(video,"flashhead_lite",root/"outputs/benchmarks/flashhead-pro-wsl/man-steps/input.png")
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

with contextlib.ExitStack() as stack:
    replay = "--replay" in sys.argv
    portrait = "outputs/benchmarks/flashhead-pro-wsl/man-steps/input.png"
    reference = []
    if replay:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        case = Path(sys.argv[sys.argv.index("--replay")+1]).resolve(strict=True)
        portrait = str(case/"portrait.png")
        reference = ["--reference",str(case/"reference.wav"),"--transcript",str(case/"transcript.txt")]
        folder = folder/"replay"
        folder.mkdir(exist_ok=True)
        class Fixture(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream")
                self.end_headers()
                for part in ["今天广州多云，","有短时阵雨。","气温二十六到三十一摄氏度，","湿度大。","体感闷热，出门记得带伞。","注意防暑和防晒哦。"]:
                    time.sleep(.16)
                    msg = json.dumps({"choices":[{"index":0,"delta":{"content":part}}]})
                    self.wfile.write(f"data: {msg}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1",0),Fixture))
        Thread(target=server.serve_forever,daemon=True).start()
        stack.callback(server.shutdown)
        os.environ.update(E2E_API_KEY="fixture",E2E_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                          CIVAL_FLASH_PLAYBACK_BUFFER="1")
    t,voice=launch(stack,"cosyvoice3","integrations.tts.server",["--tts","cosyvoice3","--realtime",*reference])
    v,video=launch(stack,"flashhead","integrations.flashhead.worker",["--portrait",portrait,"--model-type","lite","--lite-realtime"])
    for proc,url in [(t,voice),(v,video)]:
        for _ in range(450):
            if proc.poll() is not None: raise RuntimeError("Service stopped: "+url)
            try:
                with urlopen(url+"/health",timeout=1) as r: print(r.read())
                break
            except OSError: time.sleep(1)
        else: raise TimeoutError(url)
    if "--webrtc" in sys.argv:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        dataset=Path(sys.argv[sys.argv.index("--webrtc")+1]).resolve(strict=True)
        subprocess.run([sys.executable,"-u","eval/e2e/run_live_e2e_case.py","--case","E2E-19",
                        "--model","flashhead_lite","--avatar","flashhead_lite","--tts","cosyvoice3",
                        "--tts-server",voice,"--worker-port",video.split(":")[-1],"--port",str(port),
                        "--portrait",portrait,"--output-root",str(folder/"webrtc"),
                        "--mode","chat" if replay else "echo","--dataset",str(dataset),"--min-requests","1","--duration","180"],
                       cwd=root,check=True)
    else:
        for i in range(3):
            run(folder/f"joint-{i}")
