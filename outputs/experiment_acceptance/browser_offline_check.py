import asyncio, base64, json, subprocess, wave
from pathlib import Path
from socket import socket
import aiohttp

from uuid import uuid4
root=Path.cwd()
out=root/"outputs/experiment_acceptance"
assets=root/"outputs/e2e05_liveportrait_cosyvoice2/20261215/assets"
texts=root/"outputs/e2e_musetalk_cosyvoice2/20261214"
edge=Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
python=root/"local_models/envs/livetalking/python.exe"

def port():
    with socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]

async def test():
    cport,dport=port(),port()
    url=f"http://127.0.0.1:{cport}"
    debug=f"http://127.0.0.1:{dport}"
    processes=[]
    profile=out/("edge_test_"+uuid4().hex[:8])
    edge_log=(out/"edge_offline.log").open("wb")
    with (out/"offline_controller.log").open("wb") as log:
        processes.append(subprocess.Popen([str(python),"-u","-B","run_experiment.py","--port",str(cport)],stdout=log,stderr=log))
    processes.append(subprocess.Popen([str(edge),"--headless=new","--disable-gpu","--no-first-run",
        "--autoplay-policy=no-user-gesture-required",f"--remote-debugging-port={dport}",
        "--remote-debugging-address=127.0.0.1",f"--user-data-dir={profile}","about:blank"],
        stdout=edge_log,stderr=edge_log))
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as http:
            for _ in range(30):
                try:
                    async with http.get(debug+"/json/list") as r:
                        target=next(p for p in await r.json() if p["type"]=="page")
                    async with http.get(url+"/controller/state") as r:
                        assert r.ok
                    break
                except (aiohttp.ClientError, StopIteration):
                    await asyncio.sleep(1)
            else: raise RuntimeError("Browser or controller failed to start")
            async with http.ws_connect(target["webSocketDebuggerUrl"],receive_timeout=25,max_msg_size=67108864) as ws:
                counter=0
                async def cdp(method, **params):
                    nonlocal counter
                    counter+=1
                    await ws.send_json({"id":counter,"method":method,"params":params})
                    while True:
                        message=await ws.receive_json()
                        if message.get("id")==counter:
                            if "error" in message: raise RuntimeError(message["error"])
                            return message.get("result",{})
                async def execute(js):
                    obj=await cdp("Runtime.evaluate",expression=js,returnByValue=True,awaitPromise=True)
                    if "exceptionDetails" in obj: raise RuntimeError(obj["exceptionDetails"])
                    return obj["result"].get("value")
                async def until(js, seconds):
                    for _ in range(seconds):
                        if await execute(js): return
                        state=await execute("document.querySelector('#status')?.textContent")
                        if state and ("状态码" in state or "启动超时" in state or "LLM 请求失败" in state):
                            raise RuntimeError(state)
                        await asyncio.sleep(1)
                    raise RuntimeError(await execute("document.querySelector('#status')?.textContent"))
                await cdp("Emulation.setDeviceMetricsOverride",width=1280,height=1040,deviceScaleFactor=1,mobile=False)
                await cdp("Page.navigate",url=url+"/experiment.html")
                await until("document.querySelector('#managed')?.hidden === false",25)
                await execute("const p=document.querySelector('#preset');p.value='离线回放';p.dispatchEvent(new Event('change'))")
                document=await cdp("DOM.getDocument")
                full = root/"outputs/e2e05_hybrid_full/20261215/run2/P1"
                suite=json.loads((full/"suite.json").read_text(encoding="utf-8"))
                run=Path(next(job["path"] for job in suite["jobs"] if job["job"]=="long"))/"run.json"
                for selector,file in (("#movie",full/"P1_E2E05_hybrid_long.mp4"),("#report",run)):
                    found=await cdp("DOM.querySelector",nodeId=document["root"]["nodeId"],selector=selector)
                    await cdp("DOM.setFileInputFiles",files=[str(file)],nodeId=found["nodeId"])
                await until("document.querySelector('#video').duration>200 && document.querySelector('#metrics').textContent.includes('LLM 首字')",20)
                print("Offline preview loaded both the 210-second video and historical metrics.", flush=True)
                try: await cdp("Browser.close")
                except Exception: pass
    finally:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as http:
            try:
                async with http.post(url+"/controller/stop",headers={"Origin":url}) as r:
                    await r.read()
            except (aiohttp.ClientError, asyncio.TimeoutError): pass
        for p in reversed(processes):
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=20)

asyncio.run(test())
