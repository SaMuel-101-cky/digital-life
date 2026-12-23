param(
    [Parameter(Mandatory)][string]$CaseId,
    [Parameter(Mandatory)][ValidateSet('wav2lip','musetalk','liveportrait','echomimic_v2','flashhead_lite','flashhead_pro','ditto')][string]$Model,
    [Parameter(Mandatory)][string]$Avatar,
    [Parameter(Mandatory)][ValidateSet('cosyvoice','edgetts','gpt-sovits','openvoice','cosyvoice3','cosyvoice3-rl','qwen3-tts-0.6b','dots-tts','voxcpm2','moss-tts-nano','qwen3-tts-1.7b','moss-tts-realtime','zonos3-mini')][string]$Tts,
    [string]$LocalRoot = (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent),
    [string]$OutputRoot = '',
    [string]$TtsServer = '',
    [string]$RefFile = '',
    [string]$PromptFile = '',
    [string]$Portrait = '',
    [int]$WorkerPort = 0,
    [ValidateSet('chat','echo')][string]$Mode = 'chat',
    [string]$LlmProvider = '',
    [string]$LlmModel = '',
    [int]$DurationSeconds = 180,
    [int]$Port = 8014,
    [int]$GpuIndex = 0,
    [int]$BatchSize = 4,
    [int]$MinRequests = 3,
    [ValidateRange(1,7200)][int]$ReplyTimeoutSeconds = 60,
    [switch]$SkipInterruption,
    [switch]$SingleRequest,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$python = Join-Path $LocalRoot 'local_models/envs/livetalking/python.exe'
$arguments = @((Join-Path $PSScriptRoot 'run_live_e2e_case.py'), '--case', $CaseId,
    '--model', $Model, '--avatar', $Avatar, '--tts', $Tts, '--local-root', $LocalRoot,
    '--mode', $Mode, '--duration', "$DurationSeconds", '--port', "$Port",
    '--batch-size', "$BatchSize", '--gpu-index', "$GpuIndex", '--min-requests', "$MinRequests",
    '--reply-timeout', "$ReplyTimeoutSeconds")
if ($WorkerPort) { $arguments += @('--worker-port', "$WorkerPort") }
foreach ($pair in @(@('--output-root',$OutputRoot),@('--tts-server',$TtsServer),
    @('--portrait',$Portrait),@('--prompt-file',$PromptFile),@('--ref-file',$RefFile),@('--llm-provider',$LlmProvider),@('--llm-model',$LlmModel))) {
    if ($pair[1]) { $arguments += $pair }
}
if ($SkipInterruption) { $arguments += '--skip-interruption' }
if ($SingleRequest) { $arguments += '--single-request' }
if ($DryRun) { $arguments += '--dry-run' }
& $python @arguments
exit $LASTEXITCODE
