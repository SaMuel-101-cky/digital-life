param(
    [Parameter(Mandatory)][string]$CaseId,
    [Parameter(Mandatory)][ValidateSet('wav2lip','musetalk','liveportrait','echomimic_v2')][string]$Model,
    [Parameter(Mandatory)][string]$Avatar,
    [Parameter(Mandatory)][ValidateSet('cosyvoice','edgetts','gpt-sovits','openvoice','cosyvoice3','cosyvoice3-rl','qwen3-tts-0.6b','dots-tts','voxcpm2','moss-tts-nano','qwen3-tts-1.7b','moss-tts-realtime','zonos3-mini')][string]$Tts,
    [string]$LocalRoot = (Split-Path $PSScriptRoot -Parent),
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

if ($PromptFile -and -not (Test-Path -LiteralPath $PromptFile) -and
    $PromptFile -match '(?:^|[\\/])eval[\\/]prompts[\\/]echo_smoke\.txt$') {
    $PSBoundParameters["PromptFile"] = Join-Path $PSScriptRoot 'e2e/prompts/echo_smoke.txt'
}

& (Join-Path $PSScriptRoot "e2e/run_live_e2e_case.ps1") @PSBoundParameters
exit $LASTEXITCODE
