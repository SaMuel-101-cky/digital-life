import os
import sys
import csv
import random
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

repo = ROOT / "local_models/repos/tts/CosyVoice3"
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "third_party/Matcha-TTS"))

import numpy as np
import torch
import soundfile as sf

from cosyvoice.cli.cosyvoice import CosyVoice3
from eval.models.tts_quality import CampPlusEmbedder, cosine_similarity

model_dir = ROOT / "local_models/models/tts/Fun-CosyVoice3-0.5B-2512"
out = ROOT / "outputs/benchmarks/cosyvoice3-flow-simulation"
out.mkdir(parents=True, exist_ok=True)

man_dir = ROOT / "test_assets/video/man_and_woman"
tts_dir = ROOT / "test_assets/tts"

profiles = [
    ("male", man_dir / "P1_man_reference_3-10.5s.wav",
     "今天中方宣布了一系列扩大开放的新举措，在出入境方面，有十项新政。"),
    ("female", man_dir / "P2_woman_reference_0-8s.wav",
     "伊朗总统佩泽西昂今天说他已指示外交部长阿拉格齐同美国进行公平公正谈判。"),
    ("demo", tts_dir / "reference_demo/reference.wav",
     (tts_dir / "reference_demo/transcript.txt").read_text(encoding="utf-8-sig").strip()),
    ("seed", tts_dir / "reference_seed/reference.wav",
     (tts_dir / "reference_seed/transcript.txt").read_text(encoding="utf-8-sig").strip()),
]

texts = [
    "你好，欢迎回来。今天过得怎么样？",
    "我们先深呼吸，轻轻活动肩膀，再慢慢放松下来。",
]

model = CosyVoice3(str(model_dir), fp16=True)
embedder = CampPlusEmbedder(model_dir / "campplus.onnx")
step_setting = {"steps": 10}


def set_steps(module, args, kwargs):
    if "n_timesteps" not in kwargs:
        raise RuntimeError("当前 Flow 接口不支持 n_timesteps hook")
    return args, dict(kwargs, n_timesteps=step_setting["steps"])


hook = model.model.flow.decoder.register_forward_pre_hook(set_steps, with_kwargs=True)
rows = []

try:
    for name, ref, transcript in profiles:
        ref_emb = embedder.embed(ref)
        prompt = transcript
        if "<|endofprompt|>" not in prompt:
            prompt = "You are a helpful assistant.<|endofprompt|>" + prompt
        speaker_id = "flow_test_" + name
        model.add_zero_shot_spk(prompt, str(ref), speaker_id)
        initial_hop = model.model.token_hop_len

        for text_id, text in enumerate(texts):
            for repeat in range(2):
                for steps in (10, 8, 6, 5):
                    step_setting["steps"] = steps
                    model.model.token_hop_len = initial_hop
                    seed = 42 + repeat
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    blocks = []
                    first = None
                    start = perf_counter()
                    for item in model.inference_zero_shot(
                        text, prompt, str(ref), zero_shot_spk_id=speaker_id, stream=True
                    ):
                        audio = item["tts_speech"].detach().float().cpu().numpy().reshape(-1)
                        if first is None:
                            first = perf_counter() - start
                        blocks.append(audio)
                    elapsed = perf_counter() - start
                    if not blocks:
                        raise RuntimeError("No audio generated")
                    audio = np.concatenate(blocks)
                    sr = int(model.sample_rate)
                    wav = out / f"{name}_text{text_id}_r{repeat}_s{steps}.wav"
                    sf.write(str(wav), audio, sr, subtype="PCM_16")
                    sim = cosine_similarity(ref_emb, embedder.embed(wav))
                    duration = len(audio) / sr
                    row = dict(speaker=name, text_id=text_id, repeat=repeat,
                               steps=steps, sim=round(sim, 4), first_s=round(first, 3),
                               rtf=round(elapsed / duration, 3),
                               duration_s=round(duration, 3), wav=str(wav))
                    rows.append(row)
                    print(row, flush=True)
                    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                        writer.writeheader()
                        writer.writerows(rows)
finally:
    hook.remove()

print("\n各步数平均结果")
for steps in (10, 8, 6, 5):
    group = [r for r in rows if r["steps"] == steps]
    print(steps, "SIM =", round(np.mean([r["sim"] for r in group]), 4),
          "首包 =", round(np.mean([r["first_s"] for r in group]), 3),
          "RTF =", round(np.mean([r["rtf"] for r in group]), 3))
