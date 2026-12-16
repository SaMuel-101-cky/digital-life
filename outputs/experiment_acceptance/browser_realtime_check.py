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
    edge_log=(out/"edge_debug.log").open("wb")
    with (out/"realtime_browser_controller.log").open("wb") as log:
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
                await execute("const p=document.querySelector('#preset');p.value='MuseTalk 实时优化';p.dispatchEvent(new Event('change')); const r=document.querySelector('#realtimeSource');r.value='custom';r.dispatchEvent(new Event('change'))")
                document=await cdp("DOM.getDocument")
                for selector,file in (("#portrait",assets/"P2_portrait.png"),("#reference",assets/"P2_reference.wav")):
                    found=await cdp("DOM.querySelector",nodeId=document["root"]["nodeId"],selector=selector)
                    await cdp("DOM.setFileInputFiles",files=[str(file)],nodeId=found["nodeId"])
                transcript=(texts/"P2_reference_text.txt").read_text(encoding="utf-8-sig").strip()
                await execute("document.querySelector('#transcript').value="+json.dumps(transcript))
                await execute("document.querySelector('#startChain').click()")
                await until("document.querySelector('#send').disabled === false && document.querySelector('#record').disabled === false",450)
                await execute("document.querySelector('#record').click(); document.querySelector('#message').value='请只说一句：你好，欢迎来到实验台。'; document.querySelector('#send').click()")
                await until("document.querySelector('#reply').textContent.trim().length>0",75)
                await until("document.querySelector('#metrics').textContent.includes('首非静音采样（约）') && [...document.querySelectorAll('#metrics dt')].find(x=>x.textContent.startsWith('首非静音')).nextSibling.textContent.includes('秒')",100)
                await asyncio.sleep(4)
                await execute("document.querySelector('#record').click()")
                await until("document.querySelector('#download').hidden===false",15)
                downloads=out/("download_"+uuid4().hex[:8])
                downloads.mkdir()
                await cdp("Browser.setDownloadBehavior",behavior="allow",downloadPath=str(downloads))
                filename=await execute("document.querySelector('#download').download")
                await execute("document.querySelector('#download').click()")
                for _ in range(25):
                    downloaded=downloads/filename
                    if downloaded.is_file() and downloaded.stat().st_size>10_000:
                        break
                    await asyncio.sleep(1)
                else:
                    raise RuntimeError(f"Browser download missing: {filename}")
                from shutil import copy2
                copy2(downloaded, out/("browser_realtime_custom"+downloaded.suffix))
                metrics=await execute("document.querySelector('#metrics').textContent")
                reply=await execute("document.querySelector('#reply').textContent")
                (out/"realtime_custom_acceptance.json").write_text(json.dumps({"reply":reply,"metrics":metrics},ensure_ascii=False),encoding="utf-8")
                shot=await cdp("Page.captureScreenshot",format="png")
                (out/"experiment_realtime.png").write_bytes(base64.b64decode(shot["data"]))
                print("Browser upload, fusion chat, metrics and recording passed", flush=True)
                await execute("document.querySelector('#stopChain').click()")
                await until("document.querySelector('#status').textContent==='链路已停止'",40)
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
