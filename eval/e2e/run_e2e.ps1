param(
 [Parameter(Mandatory)][ValidatePattern('^E2E-(0[1-9]|1[0-9]|2[01])$')][string]$CaseId,
 [ValidateSet('long','interrupt','both')][string]$Step='both',
 [ValidateSet('echo','chat')][string]$Mode='chat',
 [ValidateRange(0,100)][int]$Rounds=0,
 [ValidateSet('cosyvoice','gpt-sovits','openvoice')][string]$SelectedTts,
 [string]$Config='',
 [string]$Portrait='',
 [string]$ReferenceAudio='',
 [string]$ReferenceText='',
 [string]$ReferenceTextFile='',
 [switch]$UseExistingServices,
 [switch]$UseFaceCrop,
 [ValidateRange(1,65535)][int]$Port,
 [string[]]$DatasetCase,
 [ValidateRange(1,100)][int]$Repeats,
 [switch]$LegacyTimed,
 [switch]$DryRun
)
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if(-not $Config){$Config=Join-Path $PSScriptRoot 'e2e_cases.json'}
$options=@('--case',$CaseId.ToUpperInvariant(),'--step',$Step.ToLowerInvariant(),'--mode',$Mode.ToLowerInvariant(),'--config',$Config,'--rounds',"$Rounds")
if($DryRun){$options+='--dry-run'}
if($SelectedTts){$options+=@('--selected-tts',$SelectedTts.ToLowerInvariant())}
if($Portrait){$options+=@('--portrait',$Portrait)}
if($ReferenceAudio){$options+=@('--reference-audio',$ReferenceAudio)}
if($ReferenceText){$options+=@('--reference-text',$ReferenceText)}
if($ReferenceTextFile){$options+=@('--reference-text-file',$ReferenceTextFile)}
if($UseExistingServices){$options+='--use-existing-services'}
if($UseFaceCrop){$options+='--use-face-crop'}
if($Port){$options+=@('--port',"$Port")}
foreach($id in $DatasetCase){$options+=@('--dataset-case',$id)}
if($Repeats){$options+=@('--repeats',"$Repeats")}
if($LegacyTimed){$options+='--legacy-timed'}
& "$root/local_models/envs/livetalking/python.exe" -B "$PSScriptRoot/e2e_suite.py" @options
exit $LASTEXITCODE
