param(
 [Parameter(Mandatory)][ValidatePattern('^E2E-0[1-7]$')][string]$CaseId,
 [ValidateSet('long','interrupt','both')][string]$Step='both',
 [ValidateSet('echo','chat')][string]$Mode='chat',
 [ValidateRange(0,100)][int]$Rounds=0,
 [ValidateSet('cosyvoice','gpt-sovits','openvoice')][string]$SelectedTts,
 [string]$Config="$PSScriptRoot/e2e_cases.json",
 [switch]$DryRun
)
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$options=@('--case',$CaseId.ToUpperInvariant(),'--step',$Step.ToLowerInvariant(),'--mode',$Mode.ToLowerInvariant(),'--config',$Config,'--rounds',"$Rounds")
if($DryRun){$options+='--dry-run'}
if($SelectedTts){$options+=@('--selected-tts',$SelectedTts.ToLowerInvariant())}
& "$root/local_models/envs/livetalking/python.exe" -B "$PSScriptRoot/e2e_suite.py" @options
exit $LASTEXITCODE
