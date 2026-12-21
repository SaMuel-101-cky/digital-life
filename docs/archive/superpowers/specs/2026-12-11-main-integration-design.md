# Prepare all integrations for main

User request: combine local LivePortrait-adapter with repository-maintained CosyVoice, migrated avatar patches and eval, and prepare all changes for main. Actual model benchmarks remain assigned to the user.

Create codex/main-integration from codex/cosyvoice-integration and merge LivePortrait-adapter with history. Keep root entry points compatible. run_liveportrait registers the current CosyVoice plugin when selected, preserves other TTS options, pins the 25 FPS/single-session prototype contract and exposes --local-root/--check. Extend eval routing to liveportrait/E2E-05 with portrait and worker-port options. Preserve stage metadata in the avatar override. Version the existing local opset20 config while leaving model conversions, weights and environments local. Include the current local test-assets ignore policy and ignore FasterLivePortrait checkout.

Validate pure launch/routing behavior, syntax and dependency-compatible unit tests without loading model weights or running benchmarks. Review combined code. Prepare a local commit and merge notes; do not push or move main until requested. Deferred service exception recovery and continuous-performance acceptance remain documented limits.
