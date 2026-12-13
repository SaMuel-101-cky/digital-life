param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('E2E-01', 'E2E-02', 'E2E-03', 'E2E-04', 'E2E-05', 'E2E-06', 'E2E-07')]
    [string]$CaseId,
    [string]$OutputRoot = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'local_models/results/eval'),
    [ValidateRange(250, 10000)]
    [int]$IntervalMs = 500,
    [ValidateRange(1, 7200)]
    [int]$DurationSeconds = 240,
    [ValidateRange(0, 127)]
    [int]$GpuIndex = 0,
    [string]$StopFile,
    [string]$CorrelationFile
)

$ErrorActionPreference = 'Stop'
$smi = (Get-Command nvidia-smi.exe -CommandType Application).Source
$gpuIdentity = (& $smi -i $GpuIndex --query-gpu=name,driver_version,memory.total --format=csv,noheader).Trim()
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$out = Join-Path $OutputRoot "$CaseId-resources-$stamp"
New-Item -ItemType Directory -Path $out -Force | Out-Null
$gpuCsv = Join-Path $out 'gpu.csv'
$adapterCsv = Join-Path $out 'windows_gpu_adapters.csv'
$elapsed = [Diagnostics.Stopwatch]::StartNew()
$peakMiB = $null
$count = 0
$adapterStatus = 'available'

try {
    $null = Get-CimClass -ClassName 'Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory'
} catch {
    $adapterStatus = 'unavailable'
    Write-Warning 'Windows GPU adapter counters unavailable; shared memory will be unmeasured.'
}

Write-Host "Sampling $CaseId GPU $GpuIndex. Start the measured request now. Output: $out"
try {
    while ($elapsed.Elapsed.TotalSeconds -lt $DurationSeconds -and
           (-not $StopFile -or -not (Test-Path -LiteralPath $StopFile))) {
        $sampleStarted = $elapsed.ElapsedMilliseconds
        $utc = [DateTimeOffset]::UtcNow.ToString('o')
        $value = & $smi -i $GpuIndex --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0 -or "$value" -notmatch '^\s*(\d+)\s*,\s*(\d+)\s*$') {
            throw "Invalid nvidia-smi sample: $value"
        }
        $usedMiB = [int]$Matches[1]
        $utilization = [int]$Matches[2]
        $correlation = @{}
        if ($CorrelationFile -and (Test-Path -LiteralPath $CorrelationFile)) {
            try { $correlation = Get-Content -LiteralPath $CorrelationFile -Raw -Encoding UTF8 | ConvertFrom-Json }
            catch { $correlation = @{} }
        }
        $peakMiB = if ($null -eq $peakMiB) { $usedMiB } else { [Math]::Max($peakMiB, $usedMiB) }
        $count++
        [pscustomobject]@{
            utc = $utc
            elapsed_ms = $sampleStarted
            dedicated_used_mib = $usedMiB
            utilization_percent = $utilization
            request_id = $correlation.request_id
            session_id = $correlation.session_id
            request_active = $correlation.active
        } | Export-Csv -LiteralPath $gpuCsv -Append -NoTypeInformation -Encoding UTF8

        if ($adapterStatus -eq 'available') {
            try {
                $adapters = @(Get-CimInstance -ClassName 'Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory' |
                    Where-Object { $_.Name -ne '_Total' })
                $adapters | ForEach-Object {
                    [pscustomobject]@{
                        utc = $utc
                        adapter = $_.Name
                        dedicated_bytes = $_.DedicatedUsage
                        shared_bytes = $_.SharedUsage
                    }
                } | Export-Csv -LiteralPath $adapterCsv -Append -NoTypeInformation -Encoding UTF8
            } catch {
                $adapterStatus = 'partial'
                Write-Warning 'Windows GPU adapter sampling stopped; dedicated GPU sampling continues.'
            }
        }

        $sleepMs = $IntervalMs - ($elapsed.ElapsedMilliseconds - $sampleStarted)
        if ($sleepMs -gt 0) { Start-Sleep -Milliseconds $sleepMs }
    }
} finally {
    [pscustomobject]@{
        case_id = $CaseId
        gpu_index = $GpuIndex
        gpu_identity = $gpuIdentity
        samples = $count
        elapsed_s = [Math]::Round($elapsed.Elapsed.TotalSeconds, 3)
        gpu_total_dedicated_peak_mib = $peakMiB
        windows_gpu_adapter_counters = $adapterStatus
        oom_status = 'check_inference_log'
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $out 'summary.json') -Encoding UTF8
    Write-Host "Sampling output: $out"
}
