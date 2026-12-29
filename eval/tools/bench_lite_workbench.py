"""Replay existing speech through the Windows workbench Lite worker and avatar client."""
import os, sys, subprocess, time, wave, json, urllib.request, socket
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root/"LiveTalking")]
os.environ.update(NO_PROXY="127.0.0.1,localhost",PYTHONIOENCODING="utf-8",HF_HUB_OFFLINE="1")
from integrations.liveportrait.avatar import render_flash_slice
import numpy as np
out=root/"outputs/e2e/E2E-19/workbench-debug"
out.mkdir(exist_ok=True,parents=True)
with socket.socket() as sock:
    sock.bind(("127.0.0.1",0))
    port=sock.getsockname()[1]
url=f"http://127.0.0.1:{port}"
start=time.perf_counter()
with (out/"worker.log").open("w") as log:
    proc=subprocess.Popen([str(root/"local_models/envs/flashhead/python.exe"),"-B","-m","integrations.flashhead.worker","--local-root",str(root),"--portrait",str(root/"outputs/benchmarks/flashhead-pro-wsl/man-steps/input.png"),"--model-type","lite","--port",str(port)],stdout=log,stderr=log,cwd=root)
    try:
        while time.perf_counter()-start<240:
            if proc.poll() is not None: raise RuntimeError("worker exited")
            try:
                with urllib.request.urlopen(url+"/health",timeout=1) as resp:
                    settings=json.load(resp)["settings"]
                break
            except OSError: time.sleep(.3)
        else: raise TimeoutError
        stats=dict(load=time.perf_counter()-start,settings=settings,turns=[])
        print(stats,flush=True)
        length=settings["slice_len"]
        with wave.open(str(root/"test_assets/video/speech.wav")) as f:
            assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,1)
            audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("f")/32768
        for turn,count in enumerate([1,3,36,3]):
            times=[]
            for i in range(count):
                pcm=np.resize(audio,(i+1)*length*640)[-length*640:]
                info=dict(_flash_stream=f"litereplay{turn}",_flash_sequence=i)
                chunks=[SimpleNamespace(data=v,userdata=info) for v in pcm.reshape(-1,320)]
                t=time.perf_counter()
                images=render_flash_slice(url,chunks,(512,512))
                times.append(time.perf_counter()-t)
                assert len(images)==length
                if turn==2 and i in (0,35):
                    import cv2
                    cv2.imwrite(str(out/f"frame-{i}.png"),images[length//2])
            stats["turns"].append(times)
            (out/"metrics.json").write_text(json.dumps(stats,indent=2))
            print(turn,len(times),length/np.mean(times),max(times),flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
