"""Start a local 16 kHz PCM HTTP service for any supplement TTS model (11..19).

Run inside the target model's Conda environment, e.g.:
    .\\local_models\\envs\\cosyvoice3\\python.exe -B serve_tts.py --tts cosyvoice3
    .\\local_models\\envs\\qwen3-tts\\python.exe -B serve_tts.py --tts qwen3-tts-0.6b
"""
from integrations.tts.server import main

if __name__ == "__main__":
    raise SystemExit(main())
