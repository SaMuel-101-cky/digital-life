param([ValidateSet('Auto','Long','Interrupt','Web','Voice')][string]$Step='Auto',[ValidateSet('echo','chat')][string]$Mode='echo')
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if($Step -eq 'Voice'){
 & ./local_models/envs/cosyvoice/python.exe -B ./serve_cosyvoice.py --local-root $PWD
 return
}
$health=Invoke-RestMethod http://127.0.0.1:9881/health -TimeoutSec 5
if(!$health.ready -or $health.busy){throw 'CosyVoice is unavailable or busy'}
if($Step -eq 'Web'){
 & ./local_models/envs/livetalking/python.exe -B ./run_cosyvoice.py --local-root $PWD --tts-server http://127.0.0.1:9881 --transport webrtc --model wav2lip --avatar_id wav2lip256_avatar1 --max_session 1 --listenport 8013
 return
}
$params=@{CaseId='E2E-02';Model='wav2lip';Avatar='wav2lip256_avatar1';Tts='cosyvoice';LocalRoot=$PWD.Path;Mode=$Mode;Port=18014}
$folder="$PWD/local_models/results/02-$Mode-$(Get-Date -Format yyyyMMdd-HHmmss)"
Write-Host $folder
if($Step -in 'Auto','Long'){
 & ./eval/run_live_e2e_case.ps1 @params -DurationSeconds 210 -MinRequests 5 -SkipInterruption -OutputRoot "$folder/02long"
}
if($Step -in 'Auto','Interrupt'){
 1..5 | ForEach-Object {
 & ./eval/run_live_e2e_case.ps1 @params -DurationSeconds 45 -MinRequests 2 -OutputRoot "$folder/02interrupt"
 }
}
Get-ChildItem $folder -Recurse -Filter client_metrics.json |ForEach-Object {
 $m=Get-Content $_.FullName -Raw -Encoding UTF8 |ConvertFrom-Json
 [pscustomobject]@{Run=$_.Directory.Name;Status=$m.status;Requests=$m.request_count;Failures=$m.failures.event -join ','}
}
