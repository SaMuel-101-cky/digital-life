# CosyVoice2 integration

Approved direction: the user chose the repository-maintained integration proposed in chat on 2026-12-11, with CosyVoice first.

Keep upstream checkouts, environments and weights local. Track the HTTP service, LiveTalking plugin and launchers here. Defaults resolve relative to the selected local root, with CLI overrides for another machine. Use existing CosyVoice2 weights; prohibit model downloads. Support instruct2 (colleague compatibility) and zero-shot with reference transcript. Serve mono signed little-endian PCM16 at 16000 Hz over HTTP, with health and explicit errors. LiveTalking frames follow BaseTTS.chunk, preserve metadata, pad final samples, discard interrupted output. No CIVAL logging dependency.

Approaches: raw restoration is quicker but carries machine paths and unrelated measurement patches. Repository-maintained integration was selected for reproducible collaboration. Register the plugin using a guarded, in-memory addition to the pinned BaseAvatar module; do not modify upstream files. This follows the existing LivePortrait launcher pattern and can later be combined with that launcher.

Acceptance: protocol tests, actual upstream registration check, local GPU synthesis into a valid WAV, and a WebRTC echo smoke test if resources permit. Keep historical outputs and main working changes intact. No claim of real-time avatar performance from TTS validation alone.
