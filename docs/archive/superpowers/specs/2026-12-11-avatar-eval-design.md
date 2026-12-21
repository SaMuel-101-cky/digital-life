# Avatar patches and eval migration

The user requested the remote avatar-model patches and E2E evaluation scripts under eval, continuing the repository-maintained integration. Import five fixed-baseline patches (LiveTalking/Wav2Lip, LivePortrait, MuseTalk, SadTalker, EchoMimic V2). Preserve current CosyVoice registration rather than install the obsolete plugin. Provide preflight/apply and idempotent checks. Parameterize local resource root, interpreters, output paths and LLM settings. Keep raw media, environments and weights local. Support Echo smoke and Chat measurements. Preserve per-request events and real WebRTC capture. No GPU-brand restriction, no downloads. Prior deferred CosyVoice recovery remains out of scope.

Acceptance: local patch checks and application, regression tests, syntax/help checks and short Echo/GPU smoke. Do not describe this as full model/three-minute performance validation.
