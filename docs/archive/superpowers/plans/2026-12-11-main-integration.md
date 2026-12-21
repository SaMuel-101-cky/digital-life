# Main Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans.

**Goal:** Prepare a combined, compatible main candidate from both local branches.
**Architecture:** Preserve merged files/history; compose current TTS registration with the local avatar launcher; route eval to the correct launcher.
**Tech Stack:** Python, existing LiveTalking/FasterLivePortrait environments, PowerShell.
**Spec:** ../specs/2026-12-11-main-integration-design.md

## Constraints and Review Focus
No GPU/model benchmarks, downloads, pushes or main mutation. Preserve user main worktree changes. Weights/envs/upstream checkouts remain ignored. Test CosyVoice+LivePortrait routing, baseline/source guards, local-root/config handling and backward compatibility.

- [x] Inspect both branches, local changes and extra FasterLivePortrait config; merge history on codex/main-integration.
- [x] Add failing launcher/routing regression tests, implement composed registration and worker path defaults.
- [x] Extend eval and record local config/ignore policy, update combined documentation and merge notes.
- [x] Run unit/static checks, request independent review, address in-scope findings and commit candidate.

## Execution ledger

Merged both histories on codex/main-integration. 31 CPU unit tests and 3 existing timing tests pass; 20 Python files and all eval PowerShell scripts pass syntax checks. Combined plugin registration, worker path-only check and E2E-05 dry-run pass with weights_loaded=false. Remote main verified at1671869. Independent review found no blocking issues. Minor duplicate first-TTS stage events recorded in docs/CosyVoice待办.md; first matching event remains correct. No model benchmarks, downloads, main mutation or push. Local main gitignore changes remain preserved; candidate includes their known policy plus FasterLivePortrait ignore.
