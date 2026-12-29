[CmdletBinding()]
param(
    [ValidateSet('realtime','fusion','E2E-01','E2E-02','E2E-03','E2E-04','E2E-05','E2E-06','E2E-07','E2E-19','E2E-19B','E2E-20','E2E-21')]
    [string]$Preset = 'realtime',
    [ValidateSet('P1','P2')][string]$Demo = 'P1',
    [ValidateRange(1024,65535)][int]$Port = 18014,
    [string]$Photo,
    [string]$Reference,
    [string]$TranscriptFile,
    [string]$Geometry,
    [ValidateSet('cosyvoice','cosyvoice3','gpt-sovits','openvoice','edgetts')][string]$Tts,
    [string]$Ffmpeg,
    [string]$MuseTalkPython,
    [string]$RealtimeWorktree,
    [switch]$NoBrowser,
    [switch]$UiOnly,
    [switch]$AutoStart,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root 'local_models\envs\livetalking\python.exe'
$entry = Join-Path $root 'workbench\app.py'
$origin = "http://127.0.0.1:$Port"
$page = "$origin/experiment.html?v=12"
$logFolder = Join-Path $root 'outputs\workbench\launcher-logs'
$hasCustom = [bool]($Photo -or $Reference -or $TranscriptFile)
$explicitLaunch = $AutoStart -or $PSBoundParameters.ContainsKey('Preset') -or $hasCustom -or
                  $PSBoundParameters.ContainsKey('Tts') -or $PSBoundParameters.ContainsKey('Demo')
if (-not $UiOnly -and -not $explicitLaunch) {
    $UiOnly = $true
}
$presets = @{realtime='MuseTalk 实时优化'; fusion='融合方案'}
$selection = if ($presets.ContainsKey($Preset)) { $presets[$Preset] } else { $Preset }

function Resolve-RequiredFile([string]$Path) {
    $resolved = Get-Item -LiteralPath $Path -ErrorAction Stop
    if ($resolved.PSIsContainer) { throw "需要文件 $Path" }
    return $resolved.FullName
}

$null = Resolve-RequiredFile $python
$null = Resolve-RequiredFile $entry
$curl = (Get-Command curl.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
if ($hasCustom) {
    if (-not ($Photo -and $Reference -and $TranscriptFile)) {
        throw '自定义人物需要同时提供 -Photo、-Reference 和 -TranscriptFile。'
    }
    $Photo = Resolve-RequiredFile $Photo
    $Reference = Resolve-RequiredFile $Reference
    $TranscriptFile = Resolve-RequiredFile $TranscriptFile
    $transcript = [System.IO.File]::ReadAllText($TranscriptFile).Trim()
    if (-not $transcript) { throw '参考文本为空。' }
} elseif (-not $UiOnly -and $Preset -ne 'realtime') {
    $pack = Join-Path $root 'test_assets\video\man_and_woman'
    $demoMap = @{
        P1 = @('man.png', 'P1_man_reference_3-10.5s.wav', 'P1_man_transcript.txt')
        P2 = @('woman.png', 'P2_woman_reference_0-8s.wav', 'P2_woman_transcript.txt')
    }
    $legacyAssets = Join-Path $root 'outputs\e2e\E2E-05\liveportrait-cosyvoice2\20261215\assets'
    $legacyTexts = Join-Path $root 'outputs\e2e\E2E-03\musetalk-cosyvoice2\20261214'
    $packFiles = $demoMap[$Demo] | ForEach-Object { Join-Path $pack $_ }
    $legacyFiles = @(
        (Join-Path $legacyAssets "${Demo}_portrait.png"),
        (Join-Path $legacyAssets "${Demo}_reference.wav"),
        (Join-Path $legacyTexts "${Demo}_reference_text.txt")
    )
    if (($packFiles | Where-Object { -not (Test-Path -LiteralPath $_) }).Count -gt 0) {
        $legacyFiles | ForEach-Object { $null = Resolve-RequiredFile $_ }
    }
}
if ($Preset -eq 'realtime' -and $Tts -and $Tts -ne 'cosyvoice') {
    throw 'MuseTalk 实时优化使用 CosyVoice2。'
}
if ($Preset -eq 'E2E-19B' -and $Tts -and $Tts -ne 'cosyvoice3') {
    throw 'FlashHead Lite 吸气打断版使用 CosyVoice3。'
}
if ($RealtimeWorktree) {
    $RealtimeWorktree = (Resolve-Path -LiteralPath $RealtimeWorktree).Path
}
if (-not $UiOnly -and $Preset -eq 'realtime') {
    $branchDir = if ($RealtimeWorktree) { $RealtimeWorktree } elseif ($env:LIVETALKING_REALTIME_WORKTREE) {
        $env:LIVETALKING_REALTIME_WORKTREE
    } else {
        $root
    }
    $null = Resolve-RequiredFile (Join-Path $branchDir 'realtime\muse.py')
}
if ($Ffmpeg) { $Ffmpeg = Resolve-RequiredFile $Ffmpeg }
if ($MuseTalkPython) { $MuseTalkPython = Resolve-RequiredFile $MuseTalkPython }

function Get-ExperimentState {
    try {
        $state = Invoke-RestMethod -Uri "$origin/controller/state" -TimeoutSec 2
        if ($state.phase -in @('idle','starting','ready','error')) { return $state }
    } catch {}
    return $null
}

$state = Get-ExperimentState
if ($CheckOnly) {
    $phase = if ($state) { $state.phase } else { 'not running' }
    Write-Host "预检通过 | $selection | 端口 $Port | 控制器 $phase"
    return
}

if ($state -and $state.controller_version -ne 12) {
    Write-Host "检测到端口 $Port 正在运行旧版控制器，正在重启为新版控制器..."
    try {
        if ($state.phase -eq 'ready') {
            $null = & $curl --silent --max-time 10 --header "Origin: $origin" -X POST "$origin/controller/stop"
        }
    } catch {}
    $pids = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($pidItem in $pids) {
        if ($pidItem -gt 0) { Stop-Process -Id $pidItem -Force -ErrorAction SilentlyContinue }
    }
    for ($i = 0; $i -lt 16; $i++) {
        Start-Sleep -Milliseconds 300
        $state = Get-ExperimentState
        if (-not $state) { break }
    }
}

if (-not $state) {
    New-Item -ItemType Directory -Force -Path $logFolder | Out-Null
    $argsList = @('-u','-B','-m','workbench.app','--port',"$Port")
    if ($Ffmpeg) { $argsList += @('--ffmpeg',('"{0}"' -f $Ffmpeg)) }
    if ($MuseTalkPython) { $argsList += @('--musetalk-python',('"{0}"' -f $MuseTalkPython)) }
    $oldWorktree = $env:LIVETALKING_REALTIME_WORKTREE
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    try {
        if ($RealtimeWorktree) { $env:LIVETALKING_REALTIME_WORKTREE = $RealtimeWorktree }
        $controller = Start-Process -FilePath $python -ArgumentList $argsList -WorkingDirectory $root `
            -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logFolder "$stamp.out.log") `
            -RedirectStandardError (Join-Path $logFolder "$stamp.err.log")
    } finally {
        $env:LIVETALKING_REALTIME_WORKTREE = $oldWorktree
    }
    for ($i = 0; $i -lt 24; $i++) {
        if ($controller.HasExited) { throw "控制器启动失败。日志位于 $logFolder" }
        $state = Get-ExperimentState
        if ($state) { break }
        Start-Sleep -Milliseconds 500
    }
    if (-not $state) { throw "控制器未就绪，请检查端口 $Port 和 $logFolder" }
} elseif ($Ffmpeg -or $MuseTalkPython -or $RealtimeWorktree) {
    throw '控制器已经运行。FFmpeg、Python 和 worktree 参数仅在新启动控制器时生效。'
}

if (-not $UiOnly) {
    $sameOfficial = $state.phase -eq 'ready' -and $Preset -eq 'realtime' -and -not $hasCustom -and
                    $state.preset -eq $selection -and $state.motion_source -eq '官方 sun'
    if (-not $sameOfficial) {
        if ($state.phase -eq 'starting') { throw '已有链路正在启动，请待它完成后重试。' }
        if ($state.phase -eq 'ready' -and $state.origin) {
            $sessions = Invoke-RestMethod -Uri "$($state.origin)/api/admin/sessions" -TimeoutSec 4
            if ($sessions.code -ne 0) { throw '无法核实当前会话状态。' }
            if ($sessions.data.sessions | Where-Object { $_.speaking -or $_.recording }) {
                throw '当前链路正在播报或录制，请结束后再切换。'
            }
        }
        $form = @('--form-string',"preset=$selection")
        if ($Tts) { $form += @('--form-string',"tts=$Tts") }
        if ($Geometry) { $form += @('--form-string',"geometry=$Geometry") }
        if ($hasCustom) {
            $form += @('--form-string','realtime_source=custom','--form',('photo=@"{0}"' -f $Photo),
                       '--form',('reference=@"{0}"' -f $Reference),'--form-string',"transcript=$transcript")
        } elseif ($Preset -ne 'realtime') {
            $form += @('--form-string',"demo=$Demo")
        }
        $reply = & $curl --silent --show-error --fail-with-body --max-time 60 --header "Origin: $origin" @form "$origin/controller/start"
        if ($LASTEXITCODE -ne 0) { throw "链路启动请求失败 $reply" }
        $deadline = (Get-Date).AddMinutes(27)
        $last = ''
        do {
            $state = Get-ExperimentState
            if (-not $state) { throw '控制器在启动过程中失去连接。' }
            if ($state.phase -eq 'error') { throw $state.error }
            if ($state.phase -eq 'ready') {
                if ($state.preset -ne $selection) { throw '就绪方案与请求方案不一致。' }
                break
            }
            if ($state.stage -and $state.stage -ne $last) {
                Write-Host "正在启动 $($state.stage)"
                $last = $state.stage
            }
            Start-Sleep -Seconds 2
        } while ((Get-Date) -lt $deadline)
        if ($state.phase -ne 'ready') { throw '等待链路启动超时。' }
    }
    Write-Host "$selection 已就绪"
}
Write-Host $page
if (-not $NoBrowser) { Start-Process $page }
