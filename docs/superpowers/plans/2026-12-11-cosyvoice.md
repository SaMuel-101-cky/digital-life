# CosyVoice Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Run locally installed CosyVoice2 through LiveTalking from tracked repository entry points.
**Architecture:** Separate model HTTP process and LiveTalking process. Guarded runtime registration avoids copying code into ignored upstream checkouts.
**Tech Stack:** Python, NumPy, FastAPI, Uvicorn, soxr, existing CosyVoice/PyTorch environments.
**Spec:** ../specs/2026-12-11-cosyvoice-design.md

## Global Constraints
- No weights/environment downloads; paths relative to selected local root.
- Mono PCM16 little-endian, 16000 Hz. Frame size follows BaseTTS.chunk.
- Do not modify upstream source, current main changes or historical measurements.

## Review Focus
- Odd HTTP read boundaries must not corrupt PCM; reject truncated samples.
- Interrupt during a blocking read must not enqueue stale audio.
- Empty/failed inference returns HTTP error and releases exclusive model access.
- Missing local resources fail before a downloader can be invoked.
- Unsupported upstream layout fails explicitly; compatible registration is idempotent.

## Task 1: LiveTalking adapter and registration
Files: integrations/cosyvoice/adapter.py, launcher.py, run_cosyvoice.py, tests/test_cosyvoice.py.
Interfaces: pcm_frames(response, frame_samples, running); install_plugin(root); main().
- [x] Write tests for arbitrary read boundaries, variable frame size, metadata, interruption, HTTP error and guarded registration; observe failure.
- [x] Implement adapter and guarded runtime module loading.
- [x] Run tests with the real upstream BaseTTS and registry.

## Task 2: Offline model service
Files: integrations/cosyvoice/server.py, serve_cosyvoice.py, tests/test_cosyvoice_service.py.
Interfaces: create_app(engine); engine.stream(text); load_engine(args).
- [x] Test health, empty input, failed/empty inference, busy model and lock release; observe failure.
- [x] Implement local resource validation, offline loader, instruct2/zero-shot, stateful resampling and HTTP streaming.
- [x] Run complete integration suite and actual local GPU synthesis.

## Task 3: Operating instructions and smoke test
Files: docs/CosyVoice整合.md, README.md, integrations/cosyvoice/requirements.txt.
- [x] Document independent environment commands, local-root override, protocol and limits.
- [x] Check upstream remains unchanged and run WebRTC smoke where feasible.
- [x] Review changes and record verification evidence. Leave branch for user review; do not merge or push.

## Execution record

Implemented in codex/cosyvoice-integration. 16 unit tests pass. Real instruct2 synthesis produced 2.48 seconds PCM; WebRTC received 230 video frames and 124 non-silent audio frames. Independent review reported response-start cancellation lock retention and unsafe reuse after upstream model errors. On 2026-12-11 the user explicitly deferred further exceptional-path work and requested a docs backlog; see docs/CosyVoice待办.md. Normal-path validation continues; no production-hardening claim.
