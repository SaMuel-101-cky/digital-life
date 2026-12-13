param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('E2E-05', 'E2E-06')]
    [string]$CaseId,
    [Parameter(Mandatory = $true)]
    [string]$RequestScript,
    [string[]]$RequestArguments = @(),
    [string]$OutputRoot = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'local_models/results/eval'),
    [ValidateRange(1, 7200)]
    [int]$DurationSeconds = 240
)

$ErrorActionPreference = 'Stop'
$runner = (Get-Item -LiteralPath $RequestScript).FullName
$sampler = (Get-Item -LiteralPath (Join-Path $PSScriptRoot 'sample_e2e_gpu.ps1')).FullName
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$result = (New-Item -ItemType Directory -Path (Join-Path $OutputRoot "$CaseId-formal-$stamp") -Force).FullName
$stop = Join-Path $result 'sampling.stop'
$requestLog = Join-Path $result 'request.log'
$started = $null
$finished = $null
$requestSucceeded = $false
$samplerFinishedBeforeRequest = $false
$previousRunDir = $env:CIVAL_E2E_RUN_DIR
$previousCase = $env:CIVAL_E2E_CASE
$previousRequestId = $env:CIVAL_E2E_REQUEST_ID
$requestId = [guid]::NewGuid().ToString()

# The request script must block until its client-side measurement has finished.
$job = Start-Job -ArgumentList $sampler,$CaseId,$result,$DurationSeconds,$stop -ScriptBlock {
    param($script,$case,$out,$seconds,$stopFile)
    & $script -CaseId $case -OutputRoot $out -DurationSeconds $seconds -StopFile $stopFile
}

try {
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds(20)
    do {
        $gpu = Get-ChildItem -LiteralPath $result -Recurse -File -Filter 'gpu.csv' |
            Select-Object -First 1
        if ($gpu -and $gpu.Length -gt 0) { break }
        if ($job.State -in 'Failed','Stopped','Completed') {
            Receive-Job -Job $job
            throw 'Resource sampler exited before its first sample.'
        }
        if ([DateTimeOffset]::UtcNow -ge $deadline) { throw 'Resource sampler was not ready in 20 seconds.' }
        Start-Sleep -Milliseconds 100
    } while ($true)

    $env:CIVAL_E2E_RUN_DIR = $result
    $env:CIVAL_E2E_CASE = $CaseId
    $env:CIVAL_E2E_REQUEST_ID = $requestId
    $started = [DateTimeOffset]::UtcNow.ToString('o')
    $global:LASTEXITCODE = 0
    & $runner @RequestArguments *>&1 | ForEach-Object { $_.ToString() } |
        Tee-Object -FilePath $requestLog
    if (-not $? -or $LASTEXITCODE -ne 0) { throw 'Request script failed.' }
    $requestSucceeded = $true
} finally {
    $finished = [DateTimeOffset]::UtcNow.ToString('o')
    $samplerFinishedBeforeRequest = $job.State -in 'Failed','Stopped','Completed'
    New-Item -ItemType File -Path $stop -Force | Out-Null
    if (-not (Wait-Job -Job $job -Timeout 15)) { Stop-Job -Job $job }
    $samplerState = $job.State.ToString()
    Receive-Job -Job $job *>&1 | Out-File -LiteralPath (Join-Path $result 'sampler.log')
    Remove-Job -Job $job
    $env:CIVAL_E2E_RUN_DIR = $previousRunDir
    $env:CIVAL_E2E_CASE = $previousCase
    $env:CIVAL_E2E_REQUEST_ID = $previousRequestId

    [pscustomobject]@{
        case_id = $CaseId
        request_id = $requestId
        request_start_utc = $started
        request_finish_utc = $finished
        request_script_succeeded = $requestSucceeded
        sampler_state = $samplerState
        sampler_finished_before_request = $samplerFinishedBeforeRequest
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $result 'run.json') -Encoding UTF8
    Write-Host "Run evidence: $result"
}
