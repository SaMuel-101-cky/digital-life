"""Isolated local loaders for supplement TTS models (Excel M4090-11..19 / E2E-10..18).

Each loader runs inside its own model Conda environment and returns:
    (synthesize, metadata)
where ``synthesize(text: str)`` yields ``(sample_rate: int, samples: np.ndarray)``
mono float32 (or int16) 1-D PCM chunks with no online downloads attempted.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Iterator


@dataclass(frozen=True)
class TTSSpec:
    case: str
    slug: str
    name: str
    env: str
    repo: str
    model_dir: str
    device: str
    default_port: int
    uses_transcript: bool = True
    e2e_case: str = ""


TTS_SPECS: tuple[TTSSpec, ...] = (
    TTSSpec(
        case="11",
        slug="cosyvoice3",
        name="Fun-CosyVoice3-0.5B-2512",
        env="cosyvoice3",
        repo="local_models/repos/tts/CosyVoice3",
        model_dir="local_models/models/tts/Fun-CosyVoice3-0.5B-2512",
        device="cuda",
        default_port=9891,
        uses_transcript=True,
        e2e_case="E2E-10",
    ),
    TTSSpec(
        case="12",
        slug="cosyvoice3-rl",
        name="Fun-CosyVoice3-0.5B-2512_RL",
        env="cosyvoice3",
        repo="local_models/repos/tts/CosyVoice3",
        model_dir="local_models/models/tts/Fun-CosyVoice3-0.5B-2512_RL",
        device="cuda",
        default_port=9892,
        uses_transcript=True,
        e2e_case="E2E-11",
    ),
    TTSSpec(
        case="13",
        slug="qwen3-tts-0.6b",
        name="Qwen3-TTS-12Hz-0.6B-Base",
        env="qwen3-tts",
        repo="local_models/repos/tts/Qwen3-TTS",
        model_dir="local_models/models/tts/Qwen3-TTS-12Hz-0.6B-Base",
        device="cuda",
        default_port=9893,
        uses_transcript=True,
        e2e_case="E2E-12",
    ),
    TTSSpec(
        case="14",
        slug="dots-tts",
        name="dots.tts-mf-2steps",
        env="dots-tts",
        repo="local_models/repos/tts/dots.tts",
        model_dir="local_models/models/tts/dots.tts-mf-2steps",
        device="cuda",
        default_port=9894,
        uses_transcript=True,
        e2e_case="E2E-13",
    ),
    TTSSpec(
        case="15",
        slug="voxcpm2",
        name="VoxCPM2",
        env="voxcpm",
        repo="local_models/repos/tts/VoxCPM",
        model_dir="local_models/models/tts/VoxCPM2",
        device="cuda",
        default_port=9895,
        uses_transcript=True,
        e2e_case="E2E-14",
    ),
    TTSSpec(
        case="16",
        slug="moss-tts-nano",
        name="MOSS-TTS-Nano-100M ONNX",
        env="moss-tts-nano",
        repo="local_models/repos/tts/MOSS-TTS-Nano",
        model_dir="local_models/models/tts/MOSS-TTS-Nano-ONNX",
        device="cpu",
        default_port=9896,
        uses_transcript=False,
        e2e_case="E2E-15",
    ),
    TTSSpec(
        case="17",
        slug="qwen3-tts-1.7b",
        name="Qwen3-TTS-12Hz-1.7B-Base",
        env="qwen3-tts",
        repo="local_models/repos/tts/Qwen3-TTS",
        model_dir="local_models/models/tts/Qwen3-TTS-12Hz-1.7B-Base",
        device="cuda",
        default_port=9897,
        uses_transcript=True,
        e2e_case="E2E-16",
    ),
    TTSSpec(
        case="18",
        slug="moss-tts-realtime",
        name="MOSS-TTS-Realtime",
        env="moss-tts-realtime",
        repo="local_models/repos/tts/MOSS-TTS",
        model_dir="local_models/models/tts/MOSS-TTS-Realtime",
        device="cuda",
        default_port=9898,
        uses_transcript=False,
        e2e_case="E2E-17",
    ),
    TTSSpec(
        case="19",
        slug="zonos3-mini",
        name="ZONOS3-Mini",
        env="zonos3-mini",
        repo="local_models/repos/tts/ZONOS3-Mini",
        model_dir="local_models/models/tts/ZONOS3-Mini",
        device="cuda",
        default_port=9899,
        uses_transcript=False,
        e2e_case="E2E-18",
    ),
)

TTS_BY_CASE: dict[str, TTSSpec] = {spec.case: spec for spec in TTS_SPECS}
TTS_BY_SLUG: dict[str, TTSSpec] = {spec.slug: spec for spec in TTS_SPECS}
NEW_TTS_CASES: tuple[str, ...] = tuple(spec.case for spec in TTS_SPECS)
NEW_TTS_SLUGS: tuple[str, ...] = tuple(spec.slug for spec in TTS_SPECS)


def get_tts_spec(key: str) -> TTSSpec:
    normalized = str(key).strip()
    if normalized in TTS_BY_CASE:
        return TTS_BY_CASE[normalized]
    lowered = normalized.lower()
    if lowered in TTS_BY_SLUG:
        return TTS_BY_SLUG[lowered]
    raise KeyError(f"Unknown supplement TTS model: {key!r}")


def _read_transcript(path: Path | None, *, required: bool) -> str:
    if path is None:
        if required:
            raise ValueError("Reference transcript file is required")
        return ""
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if required and not text:
        raise ValueError(f"Reference transcript is empty: {path}")
    return text


def _ensure_exists(path: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Missing {label}: {resolved}")
    return resolved


def _repo_revision(repo: Path) -> str | None:
    import subprocess
    if not (repo / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def _to_mono_f32(samples: Any):
    import numpy as np
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            arr = arr.mean(axis=0)
        elif arr.shape[1] <= 8 and arr.shape[1] < arr.shape[0]:
            arr = arr.mean(axis=1)
        else:
            arr = arr.reshape(-1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _resolve_attn_implementation(dtype) -> str:
    import torch
    if (
        torch.cuda.is_available()
        and importlib.util.find_spec("flash_attn") is not None
        and dtype in {torch.float16, torch.bfloat16}
    ):
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return "flash_attention_2"
    return "sdpa" if torch.cuda.is_available() else "eager"


def _load_cosyvoice3(spec: TTSSpec, *, root: Path, reference: Path, transcript: Path | None, **_opts):
    model_dir = _ensure_exists(root / spec.model_dir, f"{spec.name} weights")
    checkout = _ensure_exists(root / spec.repo, f"{spec.name} repo")
    wetext_dir = _ensure_exists(root / "local_models/models/wetext", "wetext FST resources")
    ref_wav = _ensure_exists(reference, "reference WAV")
    ref_text = _read_transcript(transcript, required=True)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for entry in (str(checkout / "third_party/Matcha-TTS"), str(checkout)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    import modelscope

    def offline_download(*_a, **_kw):
        raise RuntimeError("Model downloads disabled; provide existing local weights")

    modelscope.snapshot_download = offline_download
    try:
        import wetext.wetext as wetext_module

        def local_wetext(model_id, *_a, **_kw):
            if model_id != "pengzhendong/wetext":
                return offline_download()
            return str(wetext_dir)

        wetext_module.snapshot_download = local_wetext
    except ImportError:
        pass

    from cosyvoice.cli.cosyvoice import CosyVoice3

    model = CosyVoice3(str(model_dir), fp16=True)
    realtime = _opts.get("realtime", False)
    if realtime:
        from integrations.cosyvoice.decoder import install
        core = model.model
        if not install(core):
            raise RuntimeError("CosyVoice3 token graph unavailable for this model")
        core.token_hop_len, core.stream_scale_factor, core.token_max_hop_len = 25, 1, 25
        if os.getenv("CIVAL_LITE_SHORT_START") == "audio":
            core.token_hop_len, core.stream_scale_factor = 24, 2
    prompt_text = ref_text if "<|endofprompt|>" in ref_text else f"You are a helpful assistant.<|endofprompt|>{ref_text}"
    spk_id = "tts_benchmark"
    model.add_zero_shot_spk(prompt_text, str(ref_wav), spk_id)
    initial_hop = getattr(model.model, "token_hop_len", None)

    def synthesize(text: str) -> Iterator[tuple[int, Any]]:
        if initial_hop is not None:
            model.model.token_hop_len = initial_hop
        output = model.inference_zero_shot(
            text,
            prompt_text,
            str(ref_wav),
            zero_shot_spk_id=spk_id,
            stream=True,
        )
        try:
            for item in output:
                speech = item["tts_speech"].detach().float().cpu().numpy()
                yield int(model.sample_rate), _to_mono_f32(speech)
        finally:
            try:
                for _ in output:
                    pass
            finally:
                output.close()

    return synthesize, {
        "backend": "CosyVoice3 (PyTorch streaming)",
        "realtime": realtime,
        "mode": "zero-shot streaming",
        "precision": "FP16 enabled",
        "cached_reference": True,
        "text_frontend": getattr(model.frontend, "text_frontend", ""),
        "sample_rate_hz": int(model.sample_rate),
        "model_dir": str(model_dir),
        "repo": str(checkout),
        "revision": _repo_revision(checkout),
    }


def _load_qwen3_tts(spec: TTSSpec, *, root: Path, reference: Path, transcript: Path | None, **_opts):
    model_dir = _ensure_exists(root / spec.model_dir, f"{spec.name} weights")
    checkout = _ensure_exists(root / spec.repo, f"{spec.name} repo")
    ref_wav = _ensure_exists(reference, "reference WAV")
    ref_text = _read_transcript(transcript, required=True)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))

    import torch
    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    attn_impl = _resolve_attn_implementation(dtype)
    model = Qwen3TTSModel.from_pretrained(
        str(model_dir),
        device_map="cuda:0",
        dtype=dtype,
        attn_implementation=attn_impl,
        local_files_only=True,
    )
    voice_clone_prompt = model.create_voice_clone_prompt(
        ref_audio=str(ref_wav),
        ref_text=ref_text,
        x_vector_only_mode=False,
    )

    def synthesize(text: str) -> Iterator[tuple[int, Any]]:
        wavs, sr = model.generate_voice_clone(
            text=text,
            language="Chinese",
            voice_clone_prompt=voice_clone_prompt,
        )
        if not wavs:
            return
        yield int(sr), _to_mono_f32(wavs[0])

    return synthesize, {
        "backend": f"Qwen3TTSModel ({attn_impl}, whole-utterance PCM)",
        "mode": "voice-clone (cached prompt)",
        "precision": str(dtype).replace("torch.", ""),
        "attn_implementation": attn_impl,
        "cached_reference": True,
        "model_dir": str(model_dir),
        "repo": str(checkout),
        "revision": _repo_revision(checkout),
    }


def _load_dots_tts(spec: TTSSpec, *, root: Path, reference: Path, transcript: Path | None, **_opts):
    model_dir = _ensure_exists(root / spec.model_dir, f"{spec.name} weights")
    checkout = _ensure_exists(root / spec.repo, f"{spec.name} repo")
    ref_wav = _ensure_exists(reference, "reference WAV")
    ref_text = _read_transcript(transcript, required=True)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    src_dir = checkout / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from dots_tts.runtime import DotsTtsRuntime

    runtime = DotsTtsRuntime.from_pretrained(
        str(model_dir),
        precision="bfloat16",
        optimize=False,
    )

    def synthesize(text: str) -> Iterator[tuple[int, Any]]:
        stream = runtime.generate_stream(
            text=text,
            prompt_audio_path=str(ref_wav),
            prompt_text=ref_text,
            language="ZH",
            normalize_text=False,
        )
        try:
            for chunk in stream:
                yield int(runtime.sample_rate), _to_mono_f32(chunk.detach().float().cpu().numpy())
        finally:
            if hasattr(stream, "close"):
                stream.close()

    return synthesize, {
        "backend": "DotsTtsRuntime (streaming, fixed 2-step sCM)",
        "mode": "continuation voice-clone streaming",
        "precision": "bfloat16",
        "optimize": False,
        "normalize_text": False,
        "sample_rate_hz": int(runtime.sample_rate),
        "model_dir": str(model_dir),
        "repo": str(checkout),
        "revision": _repo_revision(checkout),
    }


def _register_env_dll_dir() -> None:
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        lib_bin = Path(sys.executable).resolve().parent / "Library/bin"
        if lib_bin.is_dir():
            os.add_dll_directory(str(lib_bin))


def _load_voxcpm2(spec: TTSSpec, *, root: Path, reference: Path, transcript: Path | None, seed: int = 42, **_opts):
    _register_env_dll_dir()
    model_dir = _ensure_exists(root / spec.model_dir, f"{spec.name} weights")
    checkout = _ensure_exists(root / spec.repo, f"{spec.name} repo")
    ref_wav = _ensure_exists(reference, "reference WAV")
    ref_text = _read_transcript(transcript, required=True)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    src_dir = checkout / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained(
        str(model_dir),
        load_denoiser=False,
        local_files_only=True,
        optimize=False,
        device="cuda:0",
    )
    prompt_cache = model.tts_model.build_prompt_cache(
        prompt_text=ref_text,
        prompt_wav_path=str(ref_wav),
        reference_wav_path=str(ref_wav),
    )
    sample_rate = int(model.tts_model.sample_rate)

    def synthesize(text: str) -> Iterator[tuple[int, Any]]:
        clean = " ".join(str(text).splitlines()).strip()
        gen = model.tts_model._generate_with_prompt_cache(
            target_text=clean,
            prompt_cache=prompt_cache,
            cfg_value=2.0,
            inference_timesteps=10,
            streaming=True,
            seed=seed,
        )
        try:
            for wav, _, _ in gen:
                yield sample_rate, _to_mono_f32(wav.squeeze(0).detach().float().cpu().numpy())
        finally:
            if hasattr(gen, "close"):
                gen.close()

    return synthesize, {
        "backend": "VoxCPM2 (native PyTorch streaming)",
        "mode": "ultimate cloning (cached prompt)",
        "optimize": False,
        "load_denoiser": False,
        "cached_reference": True,
        "sample_rate_hz": sample_rate,
        "model_dir": str(model_dir),
        "repo": str(checkout),
        "revision": _repo_revision(checkout),
    }


def _load_moss_tts_nano(spec: TTSSpec, *, root: Path, reference: Path, threads: int = 8, seed: int = 42, **_opts):
    model_dir = _ensure_exists(root / spec.model_dir, f"{spec.name} weights")
    checkout = _ensure_exists(root / spec.repo, f"{spec.name} repo")
    ref_wav = _ensure_exists(reference, "reference WAV")

    os.environ["HF_HUB_OFFLINE"] = "1"
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))

    import numpy as np
    from onnx_tts_runtime import OnnxTtsRuntime
    from ort_cpu_runtime import _resolve_stream_decode_frame_budget

    runtime = OnnxTtsRuntime(
        model_dir=model_dir,
        thread_count=int(threads),
        execution_provider="cpu",
    )
    prompt_audio_codes = runtime.encode_reference_audio(ref_wav)
    sample_rate = int(runtime.codec_meta["codec_config"]["sample_rate"])

    def synthesize(text: str) -> Iterator[tuple[int, Any]]:
        runtime.rng = np.random.default_rng(int(seed))
        prepared = runtime.prepare_synthesis_text(
            text=text,
            voice="",
            enable_wetext=False,
            enable_normalize_tts_text=True,
        )
        text_chunks = runtime.split_voice_clone_text(str(prepared["text"]), max_tokens=75)
        out_q: queue.Queue = queue.Queue()
        stop_event = threading.Event()
        sentinel = object()

        def worker():
            try:
                for chunk_idx, chunk_text in enumerate(text_chunks):
                    if stop_event.is_set():
                        return
                    text_token_ids = runtime.encode_text(chunk_text)
                    request_rows = runtime.build_voice_clone_request_rows(prompt_audio_codes, text_token_ids)
                    pending_frames: list[list[int]] = []
                    emitted_samples = 0
                    first_emitted_at: float | None = None
                    runtime.codec_streaming_session.reset()

                    def decode_pending(force: bool) -> None:
                        nonlocal emitted_samples, first_emitted_at
                        if stop_event.is_set():
                            return
                        pending_count = len(pending_frames)
                        if pending_count <= 0:
                            return
                        budget = _resolve_stream_decode_frame_budget(
                            emitted_samples,
                            sample_rate,
                            first_emitted_at,
                        )
                        if not force and pending_count < max(1, budget):
                            return
                        take = pending_count if force else min(pending_count, max(1, budget))
                        frame_chunk = pending_frames[:take]
                        del pending_frames[:take]
                        decoded = runtime.codec_streaming_session.run_frames(frame_chunk)
                        if decoded is None:
                            return
                        audio, audio_len = decoded
                        if audio_len <= 0:
                            return
                        if first_emitted_at is None:
                            first_emitted_at = time.perf_counter()
                        emitted_samples += int(audio_len)
                        mono = _to_mono_f32(audio[0, :, :audio_len])
                        if mono.size:
                            out_q.put((sample_rate, mono))

                    def on_frame(_generated, _step, frame):
                        if stop_event.is_set():
                            raise _CancelledError
                        pending_frames.append(list(frame))
                        decode_pending(False)

                    try:
                        runtime.generate_audio_frames(request_rows, on_frame=on_frame)
                        decode_pending(True)
                    except _CancelledError:
                        return
                    finally:
                        runtime.codec_streaming_session.reset()

                    if chunk_idx < len(text_chunks) - 1 and not stop_event.is_set():
                        pause_s = runtime.estimate_voice_clone_inter_chunk_pause_seconds(chunk_text)
                        pause_samples = max(0, int(round(sample_rate * pause_s)))
                        if pause_samples > 0:
                            out_q.put((sample_rate, np.zeros((pause_samples,), dtype=np.float32)))
            except BaseException as exc:
                out_q.put(exc)
            finally:
                out_q.put(sentinel)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                item = out_q.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_event.set()
            thread.join(timeout=30)

    return synthesize, {
        "backend": "ONNX Runtime CPU (streaming codec decode)",
        "device": "cpu",
        "cpu_threads": int(threads),
        "cached_reference": True,
        "enable_wetext": False,
        "sample_rate_hz": sample_rate,
        "model_dir": str(model_dir),
        "repo": str(checkout),
        "revision": _repo_revision(checkout),
    }


class _CancelledError(Exception):
    """Internal signal to abort background generation when a stream closes early."""


def _disable_torch_compile_without_triton() -> bool:
    if importlib.util.find_spec("triton") is None:
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
        return True
    return False


def _install_windows_fcntl_shim() -> None:
    if os.name == "nt" and "fcntl" not in sys.modules:
        import types
        shim = types.ModuleType("fcntl")
        shim.LOCK_SH = 1
        shim.LOCK_EX = 2
        shim.LOCK_NB = 4
        shim.LOCK_UN = 8
        shim.flock = lambda *_a, **_kw: None
        sys.modules["fcntl"] = shim


def _load_moss_tts_realtime(spec: TTSSpec, *, root: Path, reference: Path, seed: int = 42, **_opts):
    _register_env_dll_dir()
    no_triton = _disable_torch_compile_without_triton()
    model_dir = _ensure_exists(root / spec.model_dir, f"{spec.name} weights")
    codec_dir = _ensure_exists(root / "local_models/models/tts/MOSS-Audio-Tokenizer", "MOSS-Audio-Tokenizer weights")
    checkout = _ensure_exists(root / spec.repo, f"{spec.name} repo")
    rt_dir = _ensure_exists(checkout / "moss_tts_realtime", "moss_tts_realtime directory")
    ref_wav = _ensure_exists(reference, "reference WAV")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for entry in (str(rt_dir), str(checkout)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    import numpy as np
    import torch
    import torchaudio
    from transformers import AutoModel, AutoTokenizer
    from mossttsrealtime.modeling_mossttsrealtime import MossTTSRealtime
    from mossttsrealtime.processing_mossttsrealtime import MossTTSRealtimeProcessor
    from mossttsrealtime.streaming_mossttsrealtime import (
        AudioStreamDecoder,
        MossTTSRealtimeInference,
        MossTTSRealtimeStreamingSession,
    )

    sample_rate = 24000
    chunk_duration = 0.24
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    attn_impl = _resolve_attn_implementation(dtype)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    processor = MossTTSRealtimeProcessor(tokenizer)
    model = MossTTSRealtime.from_pretrained(
        str(model_dir),
        attn_implementation=attn_impl,
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device).eval()
    codec = AutoModel.from_pretrained(
        str(codec_dir),
        trust_remote_code=True,
        local_files_only=True,
    ).to(device).eval()

    with torch.inference_mode():
        wav, sr = torchaudio.load(str(ref_wav))
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        prompt_result = codec.encode(wav.unsqueeze(0).to(device), chunk_duration=chunk_duration)
        prompt_tokens = prompt_result["audio_codes"].cpu().numpy().squeeze(1)

    inferencer = MossTTSRealtimeInference(model, tokenizer, max_length=3000)
    if no_triton:
        inferencer._should_compile_local_transformer = False
    session = MossTTSRealtimeStreamingSession(
        inferencer,
        processor,
        codec=codec,
        codec_sample_rate=sample_rate,
        codec_encode_kwargs={"chunk_duration": chunk_duration},
        prefill_text_len=processor.delay_tokens_len,
        temperature=0.8,
        top_p=0.6,
        top_k=30,
        do_sample=True,
        repetition_penalty=1.1,
        repetition_window=50,
    )
    session.set_voice_prompt_tokens(prompt_tokens)
    system_prompt = processor.make_ensemble(prompt_tokens)
    assistant_prefix_ids = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n")
    assistant_prefix = np.full(
        (len(assistant_prefix_ids), system_prompt.shape[1]),
        fill_value=processor.audio_channel_pad,
        dtype=np.int64,
    )
    assistant_prefix[:, 0] = assistant_prefix_ids
    input_ids = np.concatenate([system_prompt, assistant_prefix], axis=0)
    codebook_size = int(getattr(codec, "codebook_size", 1024))
    audio_eos_token = int(getattr(inferencer, "audio_eos_token", 1026))

    def _sanitize_tokens(tokens: torch.Tensor):
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.numel() == 0:
            return tokens
        eos_rows = (tokens[:, 0] == audio_eos_token).nonzero(as_tuple=False)
        invalid_rows = ((tokens < 0) | (tokens >= codebook_size)).any(dim=1)
        stop_idx = None
        if eos_rows.numel() > 0:
            stop_idx = int(eos_rows[0].item())
        if invalid_rows.any():
            invalid_idx = int(invalid_rows.nonzero(as_tuple=False)[0].item())
            stop_idx = invalid_idx if stop_idx is None else min(stop_idx, invalid_idx)
        return tokens[:stop_idx] if stop_idx is not None else tokens

    def _decode_frames(audio_frames, decoder):
        for frame in audio_frames:
            tokens = frame[0] if frame.dim() == 3 else frame
            tokens = _sanitize_tokens(tokens)
            if tokens.numel() == 0:
                continue
            decoder.push_tokens(tokens.detach())
            for chunk in decoder.audio_chunks():
                if chunk.numel() > 0:
                    yield sample_rate, _to_mono_f32(chunk.detach().float().cpu().numpy())

    def synthesize(text: str) -> Iterator[tuple[int, Any]]:
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        inferencer.reset_generation_state(keep_cache=False)
        session.reset_turn(input_ids=input_ids, include_system_prompt=False, reset_cache=True)
        decoder = AudioStreamDecoder(
            codec,
            chunk_frames=3,
            overlap_frames=0,
            decode_kwargs={"chunk_duration": -1},
            device=device,
        )
        with torch.inference_mode(), codec.streaming(batch_size=1):
            for ch in str(text):
                yield from _decode_frames(session.push_text(ch), decoder)
            yield from _decode_frames(session.end_text(), decoder)
            while True:
                audio_frames = session.drain(max_steps=1)
                if not audio_frames:
                    break
                yield from _decode_frames(audio_frames, decoder)
                if session.inferencer.is_finished:
                    break
            final_chunk = decoder.flush()
            if final_chunk is not None and final_chunk.numel() > 0:
                yield sample_rate, _to_mono_f32(final_chunk.detach().float().cpu().numpy())

    return synthesize, {
        "backend": f"MossTTSRealtimeStreamingSession ({attn_impl}, single-turn streaming)",
        "mode": "streaming (character-delta push + AudioStreamDecoder)",
        "precision": str(dtype).replace("torch.", ""),
        "attn_implementation": attn_impl,
        "cached_reference": True,
        "codec_dir": str(codec_dir),
        "sample_rate_hz": sample_rate,
        "model_dir": str(model_dir),
        "repo": str(checkout),
        "revision": _repo_revision(checkout),
    }


def _load_zonos3_mini(spec: TTSSpec, *, root: Path, reference: Path, seed: int = 42, **_opts):
    _install_windows_fcntl_shim()
    _disable_torch_compile_without_triton()
    os.environ.setdefault("ZONOS3_DUAL_CODEC_CUDA_GRAPH", "0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    model_dir = _ensure_exists(root / spec.model_dir, f"{spec.name} weights")
    checkout = _ensure_exists(root / spec.repo, f"{spec.name} repo")
    ref_wav = _ensure_exists(reference, "reference WAV")
    lm_dir = _ensure_exists(model_dir / "lm/zonos3_mini", "ZONOS3-Mini LM directory")
    text_rows_path = _ensure_exists(
        model_dir / "lm/zonos3_mini/text_rows/pause_tokens_s5000.pt",
        "ZONOS3-Mini pause_tokens text rows",
    )
    hf_cache = model_dir / ".hf-hub"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if hf_cache.is_dir():
        os.environ["HF_HUB_CACHE"] = str(hf_cache)

    model_src = checkout / "model/src"
    if str(model_src) not in sys.path:
        sys.path.insert(0, str(model_src))

    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from zonos3.generation import SAMPLE_RATE
    from zonos3.models.text_extra import TextExtraRows
    from zonos3.reference.lm import Zonos3LM
    from zonos3.reference.synth import ReferenceAssets, synthesize as zonos_synthesize
    from zonos3.tokenizer.dual_reference import get_encoder

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    lm = Zonos3LM.load(str(lm_dir), device=device, dtype=dtype)
    assets = ReferenceAssets.load()
    assets.grow(lm)
    lm.append_text_rows(TextExtraRows.load(str(text_rows_path)))
    # MossAutoencoder asserts bit-exact equality across warmup calls; disable
    # non-deterministic CUDA SDPA kernels during its init, then restore them.
    prev_sdp = (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.cudnn_sdp_enabled(),
    )
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        get_encoder(str(device))
    finally:
        torch.backends.cuda.enable_flash_sdp(prev_sdp[0])
        torch.backends.cuda.enable_mem_efficient_sdp(prev_sdp[1])
        torch.backends.cuda.enable_cudnn_sdp(prev_sdp[2])
    ffmpeg_bin = root / "local_models/envs/ffmpeg/Library/bin"
    if ffmpeg_bin.is_dir():
        os.environ["PATH"] = os.pathsep.join((str(ffmpeg_bin), os.environ.get("PATH", "")))

    import io
    import soundfile as sf
    wav_data, wav_sr = sf.read(str(ref_wav), dtype="float32", always_2d=False)
    wav_buf = io.BytesIO()
    sf.write(wav_buf, wav_data, int(wav_sr), format="WAV", subtype="PCM_16")
    ref_b64 = base64.b64encode(wav_buf.getvalue()).decode("ascii")

    def synthesize(text: str) -> Iterator[tuple[int, Any]]:
        out_q: queue.Queue = queue.Queue()
        stop_event = threading.Event()
        sentinel = object()
        request = {
            "text": text,
            "language": "cmn",
            "stream": True,
            "speaker_audio_base64": ref_b64,
            "speaker_audio_name": ref_wav.name,
            "seed": int(seed),
        }

        def on_audio(pcm):
            if stop_event.is_set():
                raise _CancelledError
            arr = _to_mono_f32(pcm)
            if arr.size:
                out_q.put((int(SAMPLE_RATE), arr))

        def worker():
            try:
                zonos_synthesize(
                    lm,
                    request,
                    assets=assets,
                    device=device,
                    dtype=dtype,
                    on_audio=on_audio,
                )
            except _CancelledError:
                pass
            except BaseException as exc:
                out_q.put(exc)
            finally:
                out_q.put(sentinel)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                item = out_q.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_event.set()
            thread.join(timeout=60)

    return synthesize, {
        "backend": "zonos3.reference (PyTorch prefix-stream decode)",
        "mode": "voice-clone streaming (language=cmn)",
        "precision": str(dtype).replace("torch.", ""),
        "hf_hub_cache": str(hf_cache) if hf_cache.is_dir() else "",
        "sample_rate_hz": int(SAMPLE_RATE),
        "model_dir": str(model_dir),
        "repo": str(checkout),
        "revision": _repo_revision(checkout),
    }


_LOADERS: dict[str, Callable[..., tuple[Callable[[str], Iterator[tuple[int, Any]]], dict[str, Any]]]] = {
    "11": _load_cosyvoice3,
    "12": _load_cosyvoice3,
    "13": _load_qwen3_tts,
    "14": _load_dots_tts,
    "15": _load_voxcpm2,
    "16": _load_moss_tts_nano,
    "17": _load_qwen3_tts,
    "18": _load_moss_tts_realtime,
    "19": _load_zonos3_mini,
}


def load_tts_engine(
    key: str,
    *,
    root: Path,
    reference: Path,
    transcript: Path | None = None,
    threads: int = 8,
    seed: int = 42,
    realtime: bool = False,
):
    """Load one of the supplement TTS engines (11..19 or slug) offline."""
    spec = get_tts_spec(key)
    loader = _LOADERS[spec.case]
    if realtime and spec.slug != "cosyvoice3":
        raise ValueError("Realtime profile requires cosyvoice3")
    return loader(
        spec,
        **({"realtime": True} if realtime else {}),
        root=Path(root).resolve(),
        reference=Path(reference).resolve(),
        transcript=Path(transcript).resolve() if transcript else None,
        threads=threads,
        seed=seed,
    )
