"""Replay the same text on a single warmed CosyVoice2; no API or video required."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
import wave

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from integrations.cosyvoice.server import load_engine, HOPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--token-graph", action="store_true")
    parser.add_argument("--text", default="阿里巴巴集团旗下的超大规模语言模型。")
    parser.add_argument("--profiles", nargs="+", default=["legacy:10", "fixed:10", "steady:10",
                                                        "balanced:6", "steady:6", "legacy:10"])
    parser.add_argument("--prompt-wav", type=Path, default=ROOT/"LiveTalking/data/avatars/musetalk_sun_v1/voice.wav")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    args.cosyvoice_root = ROOT/"local_models/repos/tts/CosyVoice"
    args.model_dir = args.cosyvoice_root/"pretrained_models/CosyVoice2-0.5B"
    args.wetext_dir = ROOT/"local_models/models/wetext"
    args.instruct_text = "请用自然、清晰、亲切的普通话表达，语速适中。<|endofprompt|>"
    args.mode, args.fp16, args.cache_voice = "instruct2", True, True
    engine = load_engine(args)
    import numpy as np
    import torch
    for i, profile in enumerate(args.profiles):
        policy, steps = profile.split(":")
        if policy not in HOPS or int(steps) not in (5, 6, 8, 10):
            parser.error("Unsupported profile")
        engine.configure_stream(policy, int(steps))
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        blocks = []
        start = perf_counter()
        for pcm in engine.stream(args.text):
            blocks.append((perf_counter()-start, pcm))
        elapsed = perf_counter()-start
        first = blocks[0][0]
        duration = reserve = 0
        arrivals = []
        for at, pcm in blocks:
            reserve = max(reserve, at-first-duration)
            length = len(pcm)/32000
            arrivals.append([round(at, 3), round(length, 3)])
            duration += length
        with wave.open(str(args.out/f"{i}-{policy}-{steps}.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"".join(b for _, b in blocks))
        row = dict(profile=profile, first=round(first, 3), audio=round(duration, 3),
                   rtf=round(elapsed/duration, 3), reserve=round(reserve, 3), blocks=arrivals)
        print(json.dumps(row), flush=True)
        with (args.out/"metrics.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(row), file=log)


if __name__ == "__main__":
    main()
