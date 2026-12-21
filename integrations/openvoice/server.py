"""Local MeloTTS Chinese -> OpenVoice V2 -> 16 kHz PCM bridge."""
import argparse
from functools import partial
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "local_models"
MODELS = LOCAL / "models"
TTS = LOCAL / "repos/tts"
OV = TTS / "OpenVoice/checkpoints_v2"
MELO = MODELS / "MeloTTS-Chinese"
BERT = MODELS / "melo-bert-multilingual"
WAVMARK = MODELS / "WavMark/step59000_snr39.99_pesq4.35_BERP_none0.30_mean1.81_std1.81.model.pkl"


class Voice:
    mode = "openvoice-v2-melo"
    output_rate = 16000

    def __init__(self, reference, device):
        import torch
        import wavmark
        from melo.api import TTS as Melo
        from openvoice.api import ToneColorConverter

        self.lock = Lock()
        self.melo = Melo(language="ZH", device=device, config_path=str(MELO / "config.json"),
                         ckpt_path=str(MELO / "checkpoint.pth"))
        # OpenVoice calls WavMark without a path. Supply the checkpoint already on disk.
        wavmark.load_model = partial(wavmark.load_model, path=str(WAVMARK))
        self.converter = ToneColorConverter(str(OV / "converter/config.json"), device=device)
        self.converter.load_ckpt(str(OV / "converter/checkpoint.pth"))
        self.source = torch.load(OV / "base_speakers/ses/zh.pth", map_location=device, weights_only=True)
        self.target = self.converter.extract_se(str(reference))

    def stream(self, text):
        import numpy as np
        from scipy.signal import resample_poly

        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "zh.wav")
            self.melo.tts_to_file(text, self.melo.hps.data.spk2id["ZH"], path, quiet=True)
            samples = self.converter.convert(path, self.source, self.target, message="OpenVoice")
            pcm = resample_poly(samples, self.output_rate, self.converter.hps.data.sampling_rate)
            yield (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()


def check_resources(reference):
    sys.path[:0] = [str(TTS / "MeloTTS"), str(TTS / "OpenVoice")]
    files = [reference, OV / "converter/config.json", OV / "converter/checkpoint.pth",
             OV / "base_speakers/ses/zh.pth", MELO / "config.json", MELO / "checkpoint.pth",
             BERT / "config.json", BERT / "model.safetensors", BERT / "vocab.txt", WAVMARK]
    missing = [str(path) for path in files if not path.is_file() or path.stat().st_size == 0]
    packages = ("torch", "torchaudio", "melo", "openvoice", "wavmark", "transformers", "librosa",
                "soundfile", "scipy", "fastapi", "uvicorn", "multipart", "cn2an", "pypinyin",
                "jieba", "eng_to_ipa", "unidecode", "cached_path", "g2p_en", "gruut", "fugashi", "unidic_lite")
    missing += [name for name in packages if find_spec(name) is None]
    return missing


def load_voice(reference, device):
    os.environ.setdefault("HF_HOME", str(LOCAL / "cache/huggingface"))
    os.environ.setdefault("NLTK_DATA", str(LOCAL / "envs/gsv/nltk_data"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Use the local multilingual encoder and the cached English tokenizer.
    import transformers
    for cls in (transformers.AutoTokenizer, transformers.AutoModelForMaskedLM):
        def load(name, *args, _original=cls.from_pretrained, **kwargs):
            if name == "bert-base-multilingual-uncased":
                name = str(BERT)
            elif name == "bert-base-uncased":
                name = "google-bert/bert-base-uncased"
            return _original(name, *args, **kwargs)
        cls.from_pretrained = staticmethod(load)
    return Voice(reference, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "test_assets/tts/reference_seed/reference.wav")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=9883)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    missing = check_resources(args.reference)
    if missing:
        parser.error("Missing files or Python packages: " + ", ".join(missing))
    if args.check:
        print("Basic file and package check passed. Weights not loaded.")
        return
    import uvicorn
    from integrations.cosyvoice.server import create_app
    app = create_app(load_voice(args.reference, args.device))
    app.title = "OpenVoice V2 + MeloTTS"
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
