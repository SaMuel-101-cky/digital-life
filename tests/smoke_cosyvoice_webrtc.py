"""Exercise actual LiveTalking /offer -> /human echo -> decoded audio/video.

Run in the LiveTalking environment after starting both services. This tests
transport and model output, not lip-sync quality or conversational latency.
"""
import argparse
import asyncio
import json
from pathlib import Path
import wave

async def smoke(url, out):
    import aiohttp
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    import av
    import numpy as np
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pc.addTransceiver("audio", direction="recvonly")
    pc.addTransceiver("video", direction="recvonly")
    tasks = []
    heard = asyncio.Event()
    state = {"video_frames": 0, "audio_frames": 0, "non_silent_frames": 0}
    audio = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    async def receive(track):
        while True:
            frame = await track.recv()
            if track.kind == "video":
                state["video_frames"] += 1
            else:
                for converted in resampler.resample(frame):
                    samples = converted.to_ndarray().reshape(-1)
                    audio.append(samples.tobytes())
                    state["audio_frames"] += 1
                    if np.sqrt(np.mean(samples.astype(float) ** 2)) > 100:
                        state["non_silent_frames"] += 1
                        if state["non_silent_frames"] >= 10:
                            heard.set()
    @pc.on("track")
    def on_track(track):
        tasks.append(asyncio.create_task(receive(track)))
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=100)) as client:
            await pc.setLocalDescription(await pc.createOffer())
            async with client.post(url + "/offer", json={
                "sdp": pc.localDescription.sdp, "type": "offer", "avatar": "wav2lip256_avatar1"
            }) as response:
                response.raise_for_status()
                answer = await response.json()
            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
            await asyncio.sleep(2)
            async with client.post(url + "/human", json={
                "sessionid": answer["sessionid"], "type": "echo",
                "text": "你好，这是数字生命项目的语音合成测试。"
            }) as response:
                response.raise_for_status()
                reply = await response.json()
                if reply.get("code") != 0:
                    raise RuntimeError(reply)
            await asyncio.wait_for(heard.wait(), 90)
            await asyncio.sleep(4)
            if state["video_frames"] == 0:
                raise RuntimeError("No decoded video")
            out.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out / "webrtc.wav"), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"".join(audio))
            (out / "webrtc.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(json.dumps(state))
    finally:
        for task in tasks:
            task.cancel()
        await pc.close()
        await asyncio.gather(*tasks, return_exceptions=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8013")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(smoke(args.base_url.rstrip("/"), args.out))
