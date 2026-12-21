"""Run an isolated speech or emotion benchmark in its model environment."""
import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import sys
import time
from types import SimpleNamespace
import wave

if __package__:
    from .evidence import file_record, revision, write_csv, write_json
else:
    from evidence import file_record, revision, write_csv, write_json


LEGACY_TTS_CASES = ("05", "06", "07")
NEW_TTS_CASES = ("11", "12", "13", "14", "15", "16", "17", "18", "19")
TTS_CASES = LEGACY_TTS_CASES + NEW_TTS_CASES
CPU_CASES = ("08", "16")
TRANSCRIPT_TTS_CASES = ("05", "06", "11", "12", "13", "14", "15", "17")
CASES = ("05", "06", "07", "08", "10") + NEW_TTS_CASES
EMOTION_PROMPT = "请用一个词描述这段语音表达的主要情绪。"


def percentile(values, q):
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def load_cosyvoice(args):
    from integrations.cosyvoice.server import load_engine

    checkout = args.root / "local_models/repos/tts/CosyVoice"
    engine = load_engine(SimpleNamespace(
        model_dir=checkout / "pretrained_models/CosyVoice2-0.5B",
        wetext_dir=args.root / "local_models/models/wetext", cosyvoice_root=checkout,
        prompt_wav=args.reference, prompt_text_file=args.transcript, mode="zero-shot",
        instruct_text="", fp16=True, cache_voice=False,
    ))
    # Keep the reference embedding in memory for measured requests.
    engine.model.add_zero_shot_spk(engine.prompt_text, str(args.reference), "module_benchmark")
    def synthesize(text):
        for item in engine.model.inference_zero_shot(
            text, engine.prompt_text, str(args.reference), zero_shot_spk_id="module_benchmark", stream=True
        ):
            yield engine.model_rate, item["tts_speech"].detach().float().cpu().numpy().reshape(-1)

    return synthesize, {"mode": "zero-shot streaming", "precision": "FP16 enabled", "cached_reference": True,
                        "repo": str(checkout), "revision": revision(checkout)}


def load_gpt_sovits(args):
    checkout = args.root / "local_models/repos/tts/GPT-SoVITS"
    config_path = checkout / "GPT_SoVITS/configs/tts_infer.yaml"
    os.chdir(checkout)
    sys.path[:0] = [str(checkout), str(checkout / "GPT_SoVITS")]
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    config = TTS_Config(str(config_path))
    if not str(config.device).startswith("cuda"):
        raise ValueError("Configure GPT-SoVITS for CUDA before measuring it")
    model = TTS(config)
    model.set_ref_audio(str(args.reference))
    transcript = args.transcript.read_text(encoding="utf-8-sig").strip()
    if not transcript:
        raise ValueError("Reference transcript is empty")

    def synthesize(text):
        return model.run({"text": text, "text_lang": "zh", "ref_audio_path": str(args.reference),
                          "prompt_lang": "zh", "prompt_text": transcript, "batch_size": 1,
                          "text_split_method": "cut5", "seed": args.seed, "return_fragment": True})

    return synthesize, {"mode": "streamed fragments", "version": config.version, "fp16": config.is_half,
                        "cached_reference": True, "batch_size": 1, "config": file_record(config_path),
                        "repo": str(checkout), "revision": revision(checkout)}


def load_openvoice(args):
    import numpy as np
    from integrations.openvoice.server import check_resources, load_voice

    missing = check_resources(args.reference)
    if missing:
        raise FileNotFoundError("OpenVoice prerequisites: " + ", ".join(missing))
    voice = load_voice(args.reference, "cuda:0")

    def synthesize(text):
        for pcm in voice.stream(text):
            yield voice.output_rate, np.frombuffer(pcm, dtype="<i2")

    checkout = args.root / "local_models/repos/tts/OpenVoice"
    melo = args.root / "local_models/repos/tts/MeloTTS"
    return synthesize, {"mode": "OpenVoice V2 + MeloTTS, whole utterance PCM", "cached_reference": True,
                        "melo_dtype": str(next(voice.melo.model.parameters()).dtype),
                        "converter_dtype": str(next(voice.converter.model.parameters()).dtype),
                        "repo": str(checkout), "revision": revision(checkout), "melo_revision": revision(melo)}


def load_emotion2vec(args):
    from funasr import AutoModel

    path = args.root / "local_models/models/emotion2vec_plus_large"
    if not (path / "configuration.json").is_file():
        raise FileNotFoundError(path / "configuration.json")
    model = AutoModel(model=str(path), device="cpu", disable_update=True, disable_pbar=True)

    def classify():
        result = model.generate(input=str(args.audio), granularity="utterance", extract_embedding=False)[0]
        idx = max(range(len(result["scores"])), key=result["scores"].__getitem__)
        return {"label": result["labels"][idx], "score": float(result["scores"][idx])}

    return classify, {"device": "cpu", "model": str(path), "granularity": "utterance"}


def load_qwen_audio(args):
    import inspect

    # Transformers can otherwise resolve optional Hub kernels during warm-up.
    os.environ["USE_HUB_KERNELS"] = "NO"

    import librosa
    import numpy as np
    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    path = args.qwen_model
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.float16, device_map={"": "cuda:0"}, local_files_only=True
    ).eval()
    sample_rate = processor.feature_extractor.sampling_rate
    text = processor.apply_chat_template([{"role": "user", "content": [
        {"type": "audio", "audio_url": str(args.audio)}, {"type": "text", "text": EMOTION_PROMPT}
    ]}], add_generation_prompt=True, tokenize=False)
    audio_parameter = "audios" if "audios" in inspect.signature(processor.__call__).parameters else "audio"

    def classify():
        samples, _ = librosa.load(args.audio, sr=sample_rate, mono=True)
        if len(samples) < sample_rate * 5:
            samples = np.pad(samples, (0, sample_rate * 5 - len(samples)))
        inputs = processor(text=text, **{audio_parameter: [samples]}, sampling_rate=sample_rate,
                           return_tensors="pt", padding=True).to("cuda:0", dtype=torch.float16)
        tokens = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        response = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        if not response:
            raise RuntimeError("Qwen2-Audio returned no label")
        return {"label": response}

    return classify, {"device": "cuda:0", "precision": "float16", "model": str(path), "batch_size": 1,
                      "use_hub_kernels": False,
                      "min_audio_duration_s": 5, "max_new_tokens": args.max_new_tokens, "prompt": EMOTION_PROMPT}


def wav_trial(model, text, target):
    import numpy as np

    first_ms = None
    chunks = []
    sample_rate = None
    start = time.perf_counter()
    for rate, samples in model(text):
        samples = np.asarray(samples).reshape(-1)
        if not samples.size:
            continue
        if not np.isfinite(samples).all():
            raise RuntimeError("Invalid sample values")
        if sample_rate not in (None, rate):
            raise RuntimeError("Sample rate changed during synthesis")
        sample_rate = int(rate)
        if first_ms is None:
            first_ms = (time.perf_counter() - start) * 1000
        if samples.dtype.kind == "f":
            samples = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        chunks.append(samples.astype("<i2", copy=False))
    elapsed = time.perf_counter() - start
    if not chunks or not any(chunk.any() for chunk in chunks):
        raise RuntimeError("No non-silent PCM produced")
    duration = sum(chunk.size for chunk in chunks) / sample_rate
    if target is not None:
        with wave.open(str(target), "wb") as stream:
            stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            for chunk in chunks:
                stream.writeframesraw(chunk.tobytes())
    return {"ttfa_ms": first_ms, "synthesis_s": elapsed, "audio_s": duration, "rtf": elapsed / duration,
            "sample_rate_hz": sample_rate, "pcm_chunks": len(chunks), "artifact": target.name if target else None}


def short_texts(path):
    items = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    items = [re.sub(r"^\d+[.、)]\s*", "", line).strip() for line in items]
    if not items or not all(items):
        raise ValueError("Provide benchmark text as one nonempty sentence per line")
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--tts-rounds", type=int, default=3)
    parser.add_argument("--emotion-runs", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.tts_rounds, args.emotion_runs, args.threads, args.max_new_tokens) < 1:
        parser.error("counts and thread limits must be positive")
    if not args.out.is_absolute():
        parser.error("--out must be an absolute run directory")
    args.out.mkdir(parents=True, exist_ok=True)
    tts = args.case in TTS_CASES
    is_cpu = args.case in CPU_CASES
    used_inputs = [args.reference, args.texts] if tts else [args.audio]
    if args.case in TRANSCRIPT_TTS_CASES:
        used_inputs.append(args.transcript)
    plan = {"case": args.case, "inputs": [file_record(path) for path in used_inputs],
            "python": sys.version, "interpreter": sys.executable, "seed": args.seed,
            "threads": args.threads, "warmups": 1}
    sys.path.insert(0, str(args.root))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", str(args.root / "local_models/cache/huggingface"))
    os.environ.setdefault("NLTK_DATA", str(args.root / "local_models/envs/gsv/nltk_data"))
    if args.case == "19":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if not is_cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this model environment")
    plan.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
    if args.case in NEW_TTS_CASES:
        from integrations.tts.engines import load_tts_engine

        def loader(ns):
            return load_tts_engine(
                ns.case,
                root=ns.root,
                reference=ns.reference,
                transcript=ns.transcript if ns.case in TRANSCRIPT_TTS_CASES else None,
                threads=ns.threads,
                seed=ns.seed,
            )
    else:
        loader = {"05": load_cosyvoice, "06": load_gpt_sovits, "07": load_openvoice,
                  "08": load_emotion2vec, "10": load_qwen_audio}[args.case]
    if tts:
        texts = short_texts(args.texts)
        requests = [(round_no, index, text) for round_no in range(1, args.tts_rounds + 1)
                    for index, text in enumerate(texts, 1)]
    else:
        requests = [(1, index, None) for index in range(1, args.emotion_runs + 1)]
    plan.update(planned_requests=len(requests))
    write_json(args.out / "settings.json", plan)
    start = time.perf_counter()
    model, model_config = loader(args)
    if not is_cpu:
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    plan.update(model_config=model_config, model_load_s=load_seconds)
    write_json(args.out / "settings.json", plan)

    def trial(text, target):
        if tts:
            return wav_trial(model, text, target)
        start = time.perf_counter()
        with torch.inference_mode():
            result = model()
        if not is_cpu:
            torch.cuda.synchronize()
        return {**result, "inference_ms": (time.perf_counter() - start) * 1000}

    warmup = trial(requests[0][2], None)
    write_json(args.out / "warmup.json", warmup)
    rows = []
    for round_no, index, text in requests:
        row = {"round": round_no, "request": index, "text": text}
        try:
            target = args.out / f"round-{round_no:02d}-request-{index:02d}.wav" if tts else None
            row.update(trial(text, target), status="ok")
        except Exception as error:
            row.update(status="failed", error=str(error))
        rows.append(row)
        write_csv(args.out / "trials.csv", rows)

    valid = [row for row in rows if row["status"] == "ok"]
    summary = {"load_s": load_seconds, "requests": len(rows), "successful": len(valid)}
    for key in (("ttfa_ms", "rtf") if tts else ("inference_ms",)):
        values = [row[key] for row in valid]
        if values and all(math.isfinite(value) for value in values):
            summary.update({
                key: mean(values),
                key + "_median": median(values),
                key + "_p95": percentile(values, 95),
                key + "_max": max(values),
            })
    write_json(args.out / "summary.json", summary)
    return int(len(valid) != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
