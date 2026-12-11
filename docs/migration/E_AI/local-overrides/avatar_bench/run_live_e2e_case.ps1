param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('E2E-01', 'E2E-02', 'E2E-03', 'E2E-04')]
    [string]$CaseId,
    [Parameter(Mandatory = $true)]
    [ValidateSet('wav2lip', 'musetalk')]
    [string]$Model,
    [Parameter(Mandatory = $true)]
    [string]$Avatar,
    [Parameter(Mandatory = $true)]
    [ValidateSet('edgetts', 'cosyvoice', 'gpt-sovits')]
    [string]$Tts,
    [string]$TtsServer = '',
    [string]$RefFile = '',
    [int]$DurationSeconds = 180,
    [int]$Port = 8011,
    [string]$BatchDirectory = 'E:\AI\avatar_bench\results4090\E2E-01-04-live-webrtc-20261211'
)

$ErrorActionPreference = 'Stop'
$repo = 'E:\AI\LiveTalking'
$python = 'E:\conda_envs\livetalking\python.exe'
$bench = 'E:\AI\avatar_bench'
$sampler = Join-Path $bench 'sample_e2e_gpu.ps1'
$clientScript = Join-Path $bench 'run_live_e2e_client.py'
if (-not (Test-Path -LiteralPath $repo) -or -not (Test-Path -LiteralPath $python)) {
    throw 'The existing LiveTalking repo or interpreter was not found.'
}

# Read only the local variable names and whether required values are non-empty.
$envValues = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $repo '.env')) {
    if ($line -match '^\s*(aliyun-apikey|base-url|model-name)\s*=\s*(.*?)\s*$') {
        $value = $Matches[2].Trim()
        if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        $envValues[$Matches[1]] = $value
    }
}
foreach ($name in @('aliyun-apikey', 'base-url')) {
    if (-not $envValues.ContainsKey($name) -or [string]::IsNullOrWhiteSpace($envValues[$name])) {
        throw "Local .env is missing a non-empty $name value. Values were not displayed."
    }
}
if ($envValues.ContainsKey('model-name') -and -not [string]::IsNullOrWhiteSpace($envValues['model-name'])) {
    $modelName = $envValues['model-name']
} else {
    $modelName = 'glm-5.4'
}
if ($modelName -notmatch '(?i)glm') {
    throw 'The local model-name is not a GLM model. Values were not displayed.'
}
$envValues.Clear()

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$runDir = Join-Path $BatchDirectory "$CaseId-$stamp"
New-Item -ItemType Directory -Path $runDir -Force | Out-Null
$stopFile = Join-Path $runDir 'gpu_sampling.stop'
$serverOut = Join-Path $runDir 'server.stdout.log'
$serverErr = Join-Path $runDir 'server.stderr.log'
$clientLog = Join-Path $runDir 'client.log'
$server = $null
$samplerJob = $null
$previousRunDir = $env:CIVAL_E2E_RUN_DIR
$previousCase = $env:CIVAL_E2E_CASE
$previousRequestId = $env:CIVAL_E2E_REQUEST_ID
$previousTemp = $env:TEMP
$previousTmp = $env:TMP
$previousNumbaCache = $env:NUMBA_CACHE_DIR
$requestId = [guid]::NewGuid().ToString()
$startedUtc = [DateTimeOffset]::UtcNow.ToString('o')
$runtimeRoot = Join-Path $BatchDirectory 'runtime'
$runtimeTmp = Join-Path $runtimeRoot 'tmp'
$numbaCache = Join-Path $runtimeRoot 'numba_cache'
New-Item -ItemType Directory -Path $runtimeTmp,$numbaCache -Force | Out-Null
$pythonArguments = @(
    '-u', 'app.py', '--transport', 'webrtc', '--model', $Model,
    '--avatar_id', $Avatar, '--listenport', "$Port", '--tts', $Tts,
    '--llm_provider', 'dashscope', '--llm_model', $modelName
)
if ($TtsServer) { $pythonArguments += @('--TTS_SERVER', $TtsServer) }
if ($RefFile) { $pythonArguments += @('--REF_FILE', $RefFile) }

Write-Host "正式测量：$CaseId | 模型：$Model + 阿里云百炼 $modelName + $Tts"
Write-Host "实时链路：WebRTC 客户端 -> LiveTalking:$Port -> $Model -> $Tts -> GLM"
if ($TtsServer) { Write-Host "TTS 服务端点：$TtsServer" }
Write-Host "固定输入：请只用一句自然的普通话说：你好，欢迎回来。我们在家做一次深呼吸，轻轻活动肩膀，慢慢放松下来。"
Write-Host "计划：单会话连续 $DurationSeconds 秒；至少 3 个有效请求轮次；第 1 轮语音输出中实际打断并重问；其余时间连续请求至时长结束。"
Write-Host '采集：客户端解码视频帧 FPS、请求关联首帧、非静音首音频；同一 request_id 的 LLM 首字/TTS 首音频；打断恢复；GPU dedicated/shared、利用率、OOM；3 分钟连续会话和完整录音。'
Write-Host "结果目录：$runDir"

try {
    $correlationFile = Join-Path $runDir 'active_request.json'
    $samplerJob = Start-Job -ArgumentList $sampler,$CaseId,$runDir,3600,$stopFile,$correlationFile -ScriptBlock {
        param($script,$case,$out,$seconds,$stop,$correlation)
        & $script -CaseId $case -OutputRoot $out -DurationSeconds $seconds -StopFile $stop -CorrelationFile $correlation
    }
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds(20)
    do {
        $gpuFile = Get-ChildItem -LiteralPath $runDir -Recurse -File -Filter 'gpu.csv' -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($gpuFile -and $gpuFile.Length -gt 0) { break }
        if ($samplerJob.State -in @('Failed', 'Stopped', 'Completed')) {
            Receive-Job -Job $samplerJob | Out-Null
            throw 'GPU sampler stopped before its first sample.'
        }
        if ([DateTimeOffset]::UtcNow -ge $deadline) { throw 'GPU sampler did not start.' }
        Start-Sleep -Milliseconds 200
    } while ($true)

    $env:CIVAL_E2E_RUN_DIR = $runDir
    $env:CIVAL_E2E_CASE = $CaseId
    $env:CIVAL_E2E_REQUEST_ID = $requestId
    $env:TEMP = $runtimeTmp
    $env:TMP = $runtimeTmp
    $env:NUMBA_CACHE_DIR = $numbaCache
    $argumentLine = ($pythonArguments | ForEach-Object {
        if ($_ -match '\s') { '"' + ($_ -replace '"','\"') + '"' } else { $_ }
    }) -join ' '
    $server = Start-Process -FilePath $python -ArgumentList $argumentLine -WorkingDirectory $repo `
        -RedirectStandardOutput $serverOut -RedirectStandardError $serverErr -WindowStyle Hidden -PassThru

    $deadline = [DateTimeOffset]::UtcNow.AddMinutes(10)
    do {
        if ($server.HasExited) { throw "LiveTalking exited during model startup (exit $($server.ExitCode)); see server logs." }
        $readyMarker = Select-String -LiteralPath $serverOut -SimpleMatch '[CIVAL_METRIC] server_listening' -Quiet -ErrorAction SilentlyContinue
        if ($readyMarker) { break }
        if ([DateTimeOffset]::UtcNow -ge $deadline) { throw 'LiveTalking did not finish startup within 10 minutes.' }
        Start-Sleep -Seconds 1
    } while ($true)

    $clientArguments = @(
        $clientScript, '--case', $CaseId, '--avatar', $Avatar, '--tts', $Tts,
        '--base-url', "http://127.0.0.1:$Port", '--duration', "$DurationSeconds",
        '--model-name', $modelName, '--out', $runDir
    )
    $clientStart = [DateTimeOffset]::UtcNow.ToString('o')
    & $python @clientArguments *>&1 | Tee-Object -FilePath $clientLog
    $clientExit = $LASTEXITCODE
    if ($clientExit -ne 0) { throw "Measured WebRTC client failed with exit $clientExit." }
    $clientFinish = [DateTimeOffset]::UtcNow.ToString('o')
    $clientMetrics = Get-Content -LiteralPath (Join-Path $runDir 'client_metrics.json') -Raw | ConvertFrom-Json

    if ($server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id -Force
        Wait-Process -Id $server.Id -Timeout 20 -ErrorAction SilentlyContinue
        $server = $null
    }

    $serverLogText = ''
    foreach ($logPath in @($serverOut,$serverErr)) {
        if (Test-Path -LiteralPath $logPath) {
            $serverLogText += (Get-Content -LiteralPath $logPath -ErrorAction SilentlyContinue | Out-String)
        }
    }
    $oom = $serverLogText -match '(?i)out of memory|cuda.*memory allocation|CUBLAS_STATUS_ALLOC_FAILED'
    $gitCommit = (& git -C $repo rev-parse HEAD).Trim()
    $gitDirty = [bool](& git -C $repo status --short)
    [pscustomobject]@{
        case_id = $CaseId
        avatar_model = $Model
        avatar_id = $Avatar
        tts = $Tts
        tts_server = $TtsServer
        llm_provider = 'dashscope'
        llm_model = $modelName
        duration_planned_seconds = $DurationSeconds
        started_utc = $startedUtc
        client_started_utc = $clientStart
        client_finished_utc = $clientFinish
        client_status = $clientMetrics.status
        client_failures = $clientMetrics.failures
        client_request_count = $clientMetrics.request_count
        measurement_status = if ($clientMetrics.status -eq 'completed') { 'complete' } else { 'failed; no valid E2E metrics for failed request(s)' }
        request_id_seed = $requestId
        git_commit = $gitCommit
        git_worktree_dirty = $gitDirty
        oom_seen_in_server_logs = $oom
        oom_log_scan = 'server.stdout.log and server.stderr.log searched for CUDA allocation/OOM signatures'
        shared_gpu_counter = 'See GPU sampler summary; Windows adapter shared-memory counters may be unavailable.'
        numba_cache_temp_workaround = 'TEMP, TMP and NUMBA_CACHE_DIR set process-locally to the batch runtime directory.'
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $runDir 'run.json') -Encoding UTF8
} finally {
    if ($server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id -Force
        Wait-Process -Id $server.Id -Timeout 20 -ErrorAction SilentlyContinue
    }
    New-Item -ItemType File -Path $stopFile -Force | Out-Null
    if ($samplerJob) {
        if (-not (Wait-Job -Job $samplerJob -Timeout 20)) { Stop-Job -Job $samplerJob }
        Receive-Job -Job $samplerJob *>&1 | Out-File -LiteralPath (Join-Path $runDir 'sampler.log')
        Remove-Job -Job $samplerJob
    }
    $env:CIVAL_E2E_RUN_DIR = $previousRunDir
    $env:CIVAL_E2E_CASE = $previousCase
    $env:CIVAL_E2E_REQUEST_ID = $previousRequestId
    $env:TEMP = $previousTemp
    $env:TMP = $previousTmp
    $env:NUMBA_CACHE_DIR = $previousNumbaCache
    Write-Host "测量产物目录：$runDir"
}
