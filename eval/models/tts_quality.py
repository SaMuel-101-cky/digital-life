"""Unified offline quality evaluator for TTS module benchmarks (Excel W=CER %, X=SIM 0-1).

Scans one or more ``run_avatar_suite.py`` output folders (each containing ``trials.csv`` and
synthesized ``round-XX-request-YY.wav`` files) and computes:
  - ``W``: Chinese Character Error Rate (CER, 0..100) using a single chosen ASR backend
           (``paraformer``, ``whisper``, ``qwen2audio``, or ``skip``).
  - ``X``: Speaker cosine similarity (SIM, 0..1) against the reference WAV using a single
           offline speaker embedding model (local ``campplus.onnx`` by default).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys
from typing import Any, Callable
import unicodedata

if __package__:
    from .evidence import write_csv, write_json
else:
    from evidence import write_csv, write_json

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAMPPLUS = (
    ROOT / "local_models/models/tts/Fun-CosyVoice3-0.5B-2512/campplus.onnx",
    ROOT / "local_models/repos/tts/CosyVoice/pretrained_models/CosyVoice2-0.5B/campplus.onnx",
)


def normalize_zh_text(text: str) -> str:
    """Keep CJK ideographs and ASCII alphanumerics for consistent Chinese CER scoring."""
    chars: list[str] = []
    for ch in unicodedata.normalize("NFKC", str(text or "")):
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            chars.append(ch)
        elif ch.isascii() and ch.isalnum():
            chars.append(ch.lower())
    return "".join(chars)


def edit_distance(reference: str, hypothesis: str) -> int:
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    prev = list(range(len(hypothesis) + 1))
    for i, rc in enumerate(reference, 1):
        curr = [i] + [0] * len(hypothesis)
        for j, hc in enumerate(hypothesis, 1):
            cost = 0 if rc == hc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer_pct(reference: str, hypothesis: str) -> float:
    ref = normalize_zh_text(reference)
    hyp = normalize_zh_text(hypothesis)
    if not ref:
        raise ValueError("Reference text has no scorable characters")
    return (edit_distance(ref, hyp) / len(ref)) * 100.0


def cosine_similarity(vec_a, vec_b) -> float:
    import numpy as np
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    score = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, score))


def _load_mono_16k(wav_path: Path):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    if int(sr) != 16000:
        tensor = torchaudio.functional.resample(tensor, int(sr), 16000)
    return tensor


class CampPlusEmbedder:
    """Offline 192-dim CAM++ speaker verification embedder via ONNX Runtime."""

    def __init__(self, onnx_path: Path):
        import onnxruntime

        if not onnx_path.is_file():
            raise FileNotFoundError(f"CAM++ ONNX model not found: {onnx_path}")
        opts = onnxruntime.SessionOptions()
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        self.onnx_path = onnx_path
        self.session = onnxruntime.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, wav_path: Path):
        import numpy as np
        import torchaudio.compliance.kaldi as kaldi

        speech = _load_mono_16k(wav_path)
        feat = kaldi.fbank(speech, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        out = self.session.run(None, {self.input_name: feat.unsqueeze(0).cpu().numpy()})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)


def _resolve_campplus(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    for candidate in DEFAULT_CAMPPLUS:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "No local campplus.onnx found; pass --campplus-onnx explicitly."
    )


def _load_asr(backend: str, model_spec: str | None, device: str) -> tuple[Callable[[Path], str] | None, dict[str, Any]]:
    if backend == "skip":
        return None, {"backend": "skip"}

    if backend == "paraformer":
        from funasr import AutoModel

        model_ref = model_spec or "paraformer-zh"
        model = AutoModel(model=model_ref, device=device, disable_update=True, disable_pbar=True)

        def transcribe(wav_path: Path) -> str:
            res = model.generate(input=str(wav_path))
            return str((res[0] or {}).get("text", "")).strip() if res else ""

        return transcribe, {"backend": "paraformer", "model": model_ref, "device": device}

    if backend == "whisper":
        import whisper

        model_ref = model_spec or "medium"
        model = whisper.load_model(model_ref, device=device)

        def transcribe(wav_path: Path) -> str:
            res = model.transcribe(str(wav_path), language="zh", fp16=(device != "cpu"))
            return str(res.get("text", "")).strip()

        return transcribe, {"backend": "whisper", "model": model_ref, "device": device}

    if backend == "qwen2audio":
        import inspect
        import librosa
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ["HF_HUB_OFFLINE"] = "1"
        model_path = Path(model_spec) if model_spec else ROOT / "local_models/models/Qwen2-Audio-7B-Instruct"
        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            device_map={"": device},
            local_files_only=True,
        ).eval()
        sr = processor.feature_extractor.sampling_rate
        prompt_text = "请准确转写这段中文语音的文字内容，只输出转写文本本身。"
        chat = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio", "audio_url": "local.wav"}, {"type": "text", "text": prompt_text}]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        audio_param = "audios" if "audios" in inspect.signature(processor.__call__).parameters else "audio"

        def transcribe(wav_path: Path) -> str:
            samples, _ = librosa.load(str(wav_path), sr=sr, mono=True)
            inputs = processor(
                text=chat,
                **{audio_param: [samples]},
                sampling_rate=sr,
                return_tensors="pt",
                padding=True,
            ).to(device, dtype=torch.float16)
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            text = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
            return re.sub(r"^[\"“'‘]+|[\"”'’]+$", "", text).strip()

        return transcribe, {"backend": "qwen2audio", "model": str(model_path), "device": device}

    raise ValueError(f"Unsupported ASR backend: {backend}")


def discover_case_dirs(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = raw.resolve()
        if (path / "trials.csv").is_file():
            found.append(path)
        elif path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_dir() and (child / "trials.csv").is_file():
                    found.append(child)
    return found


def evaluate_case_dir(
    case_dir: Path,
    *,
    reference_wav: Path,
    embedder: CampPlusEmbedder | None,
    ref_embedding: Any,
    transcribe: Callable[[Path], str] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trials_path = case_dir / "trials.csv"
    with trials_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    scored_rows: list[dict[str, Any]] = []
    cers: list[float] = []
    sims: list[float] = []
    for row in rows:
        artifact = (row.get("artifact") or "").strip()
        text = (row.get("text") or "").strip()
        if row.get("status") != "ok" or not artifact:
            continue
        wav_path = case_dir / artifact
        if not wav_path.is_file():
            continue
        record: dict[str, Any] = {
            "case": case_dir.name,
            "round": row.get("round"),
            "request": row.get("request"),
            "artifact": artifact,
            "reference_text": text,
            "hypothesis_text": None,
            "cer_pct": None,
            "sim": None,
        }
        if transcribe is not None and text:
            hyp = transcribe(wav_path)
            cer = compute_cer_pct(text, hyp)
            record["hypothesis_text"] = hyp
            record["cer_pct"] = round(cer, 3)
            cers.append(cer)
        if embedder is not None and ref_embedding is not None:
            emb = embedder.embed(wav_path)
            sim = cosine_similarity(ref_embedding, emb)
            record["sim"] = round(sim, 4)
            sims.append(sim)
        scored_rows.append(record)

    summary = {
        "case": case_dir.name,
        "scored_files": len(scored_rows),
        "reference_wav": str(reference_wav),
        "cer_pct": round(mean(cers), 3) if cers and all(math.isfinite(v) for v in cers) else None,
        "sim_mean": round(mean(sims), 4) if sims and all(math.isfinite(v) for v in sims) else None,
        "W": round(mean(cers), 3) if cers and all(math.isfinite(v) for v in cers) else None,
        "X": round(mean(sims), 4) if sims and all(math.isfinite(v) for v in sims) else None,
    }
    return scored_rows, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets",
        nargs="+",
        type=Path,
        help="One or more suite directories or individual case directories containing trials.csv",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "test_assets/tts/reference_seed/reference.wav",
        help="Reference WAV used for speaker similarity (SIM)",
    )
    parser.add_argument(
        "--asr-backend",
        choices=("paraformer", "whisper", "qwen2audio", "skip"),
        default="paraformer",
        help="Unified ASR backend for Chinese CER (W column)",
    )
    parser.add_argument("--asr-model", default=None, help="Local ASR model directory or model id")
    parser.add_argument("--asr-device", default="cuda:0")
    parser.add_argument("--sim-backend", choices=("campplus", "skip"), default="campplus")
    parser.add_argument("--campplus-onnx", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Output directory (defaults to first target)")
    args = parser.parse_args(argv)

    case_dirs = discover_case_dirs(args.targets)
    if not case_dirs:
        parser.error("No case directories containing trials.csv were found under targets")

    reference_wav = args.reference.resolve()
    if args.sim_backend != "skip" and not reference_wav.is_file():
        raise FileNotFoundError(f"Reference WAV not found: {reference_wav}")

    embedder = None
    ref_embedding = None
    sim_meta: dict[str, Any] = {"backend": args.sim_backend}
    if args.sim_backend == "campplus":
        onnx_path = _resolve_campplus(args.campplus_onnx)
        embedder = CampPlusEmbedder(onnx_path)
        ref_embedding = embedder.embed(reference_wav)
        sim_meta["model"] = str(onnx_path)

    transcribe, asr_meta = _load_asr(args.asr_backend, args.asr_model, args.asr_device)

    all_trials: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for case_dir in case_dirs:
        trials, summary = evaluate_case_dir(
            case_dir,
            reference_wav=reference_wav,
            embedder=embedder,
            ref_embedding=ref_embedding,
            transcribe=transcribe,
        )
        all_trials.extend(trials)
        summaries.append(summary)
        print(f"{summary['case']}: files={summary['scored_files']} W(CER%)={summary['W']} X(SIM)={summary['X']}", flush=True)

    out_dir = (args.out or args.targets[0]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "quality_trials.csv", all_trials)
    write_csv(out_dir / "quality_summary.csv", summaries)
    write_json(
        out_dir / "quality_summary.json",
        {"asr": asr_meta, "sim": sim_meta, "reference_wav": str(reference_wav), "cases": summaries},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
