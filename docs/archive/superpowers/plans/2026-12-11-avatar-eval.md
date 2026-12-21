# Avatar Patches and Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans.

**Goal:** Integrate five avatar patches and portable tools under eval.
**Architecture:** Tracked patches, preflight/apply utility and event helper; portable launchers and imported measurement clients.
**Tech Stack:** Python, Git, PowerShell 7, existing model environments.
**Spec:** ../specs/2026-12-11-avatar-eval-design.md

## Global Constraints
No weights/environment downloads. Preserve current main changes. Code under eval; outputs under local_models/results/eval. Keep existing CosyVoice plugin; do not implement deferred recovery work.

## Review Focus
Wrong baseline/conflicts rejected before mutation. Repeated application harmless. CosyVoice registration compatible. Request/session identity preserved. Empty/failed/short runs cannot pass.

## Task 1: Patches
- [ ] Test real Git application/idempotency and event metadata, observe RED.
- [ ] Import five patches and helper, implement preflight/apply utility, run tests and apply locally.

## Task 2: Evaluation scripts
- [ ] Test portable command building and result status, observe RED.
- [ ] Import tools, parameterize machine paths and model settings, add Echo entry.
- [ ] Run complete tests and Python/PowerShell syntax/help checks.

## Task 3: Verification and docs
- [ ] Run short local WebRTC/GPU smoke.
- [ ] Document usage, provenance and measurement limits.
- [ ] Independent review; fix functional defects and commit on integration branch.

## Scope update and ledger

2026-12-11: User explicitly assigned actual benchmarking to themselves and limited this task to remote-branch code integration. Patches imported/applied; portable eval tools and docs complete. Review findings about evidence status corrected with regression coverage. Actual benchmark acceptance deferred; no further warmup feature implementation. Unimplemented warmup test removed. Prior smoke failures retained in local ignored outputs. See docs/数字人测评对接记录.md for handoff.
