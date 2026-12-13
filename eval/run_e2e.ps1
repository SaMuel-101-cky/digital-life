param(
 [Parameter(Mandatory)][ValidatePattern('^E2E-0[1-7]$')][string]$CaseId,
 [ValidateSet('long','interrupt','both')][string]$Step='both',
 [ValidateSet('echo','chat')][string]$Mode='chat',
 [ValidateRange(0,100)][int]$Rounds=0,
 [ValidateSet('cosyvoice','gpt-sovits','openvoice')][string]$SelectedTts,
 [string]$Config="$PSScriptRoot/e2e/e2e_cases.json",
 [switch]$DryRun
)

& (Join-Path $PSScriptRoot "e2e/run_e2e.ps1") @PSBoundParameters
exit $LASTEXITCODE
