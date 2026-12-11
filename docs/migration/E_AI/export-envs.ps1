$ErrorActionPreference = 'Stop'
$root = 'E:\conda_envs'
$out = Join-Path $PSScriptRoot 'env-manifests'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$conda = 'D:\anaconda3\Scripts\conda.exe'
if (-not (Test-Path $conda)) { $conda = 'conda' }
$names = @('echomimicv2','emotion2vec','gpt_sovits','liveportrait','livetalking','musetalk','sadtalker')
foreach ($name in $names) {
  $prefix = Join-Path $root $name
  if (-not (Test-Path (Join-Path $prefix 'conda-meta'))) { Write-Warning "跳过不存在的环境：$prefix"; continue }
  $dest = Join-Path $out $name
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  & $conda list -p $prefix --explicit | Set-Content -LiteralPath (Join-Path $dest 'conda-explicit.txt') -Encoding UTF8
  if ($LASTEXITCODE -ne 0) { throw "conda list 导出失败：$name" }
  & $conda env export -p $prefix --from-history | Set-Content -LiteralPath (Join-Path $dest 'conda-history.yml') -Encoding UTF8
  if ($LASTEXITCODE -ne 0) { throw "conda env export 导出失败：$name" }
  Copy-Item -LiteralPath (Join-Path $prefix 'conda-meta\history') -Destination (Join-Path $dest 'conda-history.txt') -Force
  $python = Join-Path $prefix 'python.exe'
  & $python -m pip freeze --all | Set-Content -LiteralPath (Join-Path $dest 'pip-freeze.txt') -Encoding UTF8
  if ($LASTEXITCODE -ne 0) { throw "pip freeze 导出失败：$name" }
  Write-Host "已导出 $name 到 $dest"
}
Write-Host "完成。检查 pip-freeze.txt 中的本地路径依赖后再用于新电脑。"
