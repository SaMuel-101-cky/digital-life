"""Shared TTS engine loaders and local 16 kHz PCM HTTP bridge for supplement TTS models."""
from .engines import (
    NEW_TTS_CASES,
    NEW_TTS_SLUGS,
    TTS_BY_CASE,
    TTS_BY_SLUG,
    TTS_SPECS,
    get_tts_spec,
    load_tts_engine,
)

__all__ = [
    "NEW_TTS_CASES",
    "NEW_TTS_SLUGS",
    "TTS_BY_CASE",
    "TTS_BY_SLUG",
    "TTS_SPECS",
    "get_tts_spec",
    "load_tts_engine",
]
