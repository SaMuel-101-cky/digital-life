[CmdletBinding()]
param(
    [ValidateSet('cosyvoice3','qwen3-tts','dots-tts','voxcpm','moss-tts-nano','moss-tts-realtime','zonos3-mini')]
    [string[]]$Model = @('cosyvoice3','qwen3-tts','dots-tts','voxcpm','moss-tts-nano','moss-tts-realtime','zonos3-mini'),
    [string]$CondaPython,
    [string]$CondaChannel,
    [string]$CondaForgeChannel = 'conda-forge',
    [switch]$OfflineConda,
    [switch]$BaseOnly
)

$ErrorActionPreference = 'Stop'
$repos = Join-Path $PSScriptRoot 'repos/tts'
$envRoot = Join-Path $PSScriptRoot 'envs'
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot 'cache/pip'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'

$targets = @{
    'cosyvoice3'        = @{ Repo = 'CosyVoice3'; Python = '3.10'; Torch = '2.3.1'; Wheel = 'cu121' }
    'qwen3-tts'        = @{ Repo = 'Qwen3-TTS'; Python = '3.12'; Torch = '2.9.1'; Wheel = 'cu128' }
    'dots-tts'         = @{ Repo = 'dots.tts'; Python = '3.12'; Torch = '2.9.1'; Wheel = 'cu128' }
    'voxcpm'           = @{ Repo = 'VoxCPM'; Python = '3.12'; Torch = '2.9.1'; Wheel = 'cu128' }
    'moss-tts-nano'    = @{ Repo = 'MOSS-TTS-Nano'; Python = '3.12'; Torch = '2.7.0'; Wheel = 'cpu' }
    'moss-tts-realtime'= @{ Repo = 'MOSS-TTS'; Python = '3.12'; Torch = '2.9.1'; Wheel = 'cu128' }
    'zonos3-mini'      = @{ Repo = 'ZONOS3-Mini'; Python = '3.12'; Torch = '2.9.1'; Wheel = 'cu128' }
}

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program failed (exit $LASTEXITCODE): $($Arguments -join ' ')"
    }
}

function Invoke-Conda {
    param([string[]]$CondaArguments)
    if ($OfflineConda) { $CondaArguments += '--offline' }
    if ($CondaPython) {
        Invoke-Checked $CondaPython (@('-m','conda') + $CondaArguments)
    } else {
        Invoke-Checked 'conda' $CondaArguments
    }
}

foreach ($name in $Model) {
    $config = $targets[$name]
    $repo = Join-Path $repos $config.Repo
    $prefix = Join-Path $envRoot $name
    $python = Join-Path $prefix 'python.exe'

    if (-not (Test-Path -LiteralPath (Join-Path $repo 'README.md'))) {
        throw "Missing upstream checkout: $repo"
    }
    if (-not (Test-Path -LiteralPath $python)) {
        $arguments = @('create','-y','-p',$prefix,"python=$($config.Python)",'pip')
        if ($CondaChannel) { $arguments += @('--override-channels','-c',$CondaChannel) }
        Invoke-Conda $arguments
    }

    $version = & $python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'
    if ($LASTEXITCODE -ne 0 -or $version -ne $config.Python) {
        throw "Expected Python $($config.Python) at $python, found $version"
    }
    if ($BaseOnly) { continue }

    if ($name -in @('zonos3-mini','dots-tts')) {
        $patch = Join-Path $PSScriptRoot "../eval/patches/$($config.Repo).windows.patch"
        & git -C $repo apply --reverse --check $patch 2>$null
        if ($LASTEXITCODE -ne 0) {
            Invoke-Checked 'git' @('-C',$repo,'apply',$patch)
        }
    }

    if ($name -eq 'cosyvoice3') {
        & $python -m pip show pyworld 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) {
            $pyWorldArchive = Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'cache/conda') -Filter 'pyworld-0.3.4-py310*.conda' -File -ErrorAction SilentlyContinue |
                Select-Object -First 1
            if ($pyWorldArchive) {
                Invoke-Conda @('install','-y','-p',$prefix,$pyWorldArchive.FullName)
            } else {
                Invoke-Conda @('install','-y','-p',$prefix,'--override-channels','-c',$CondaForgeChannel,'pyworld=0.3.4','numpy=1.26.4')
            }
        }
        Invoke-Checked $python @('-m','pip','install','setuptools<81','wheel')
        Invoke-Checked $python @('-m','pip','install','--no-deps','--no-build-isolation','openai-whisper==20231117')
    }

    if ($name -in @('voxcpm','moss-tts-realtime')) {
        if (-not (Test-Path -LiteralPath (Join-Path $prefix 'Library/bin/avcodec-60.dll'))) {
            Invoke-Conda @('install','-y','-p',$prefix,'--override-channels','-c',$CondaForgeChannel,'ffmpeg=6.1.2')
        }
    }

    $torchVersion = "$($config.Torch)+$($config.Wheel)"
    $wheelCache = Join-Path $PSScriptRoot 'cache/pytorch'
    $abi = 'cp' + ($config.Python -replace '\.', '')
    $torchWheel = Join-Path $wheelCache "torch-$torchVersion-$abi-$abi-win_amd64.whl"
    $audioWheel = Join-Path $wheelCache "torchaudio-$torchVersion-$abi-$abi-win_amd64.whl"
    if ((Test-Path -LiteralPath $torchWheel) -and (Test-Path -LiteralPath $audioWheel)) {
        Invoke-Checked $python @('-m','pip','install',$torchWheel,$audioWheel)
    } else {
        Invoke-Checked $python @('-m','pip','install',"torch==$torchVersion","torchaudio==$torchVersion",'--index-url',"https://download.pytorch.org/whl/$($config.Wheel)")
    }
    $install = switch ($name) {
        'cosyvoice3' { @('-r',(Join-Path $repo 'requirements.txt')) }
        'dots-tts' { @('-e',$repo,'transformers==4.57.0','numpy==2.2.6') }
        'voxcpm' { @('torchcodec==0.8.1','-e',$repo) }
        'moss-tts-nano' {
            # The pinned ONNX CLI imports Torch for audio I/O. Its default CPU path does not need training or WeTextProcessing.
            @('numpy>=1.24','sentencepiece>=0.1.99','onnxruntime>=1.20','soundfile','huggingface-hub')
        }
        'moss-tts-realtime' { @('-e',"$repo[torch-runtime]",'--extra-index-url','https://download.pytorch.org/whl/cu128') }
        'zonos3-mini' { @('-e',(Join-Path $repo 'third_party/fusealign-multilingual'),'-e',(Join-Path $repo 'model')) }
        default { @('-e',$repo) }
    }
    Invoke-Checked $python (@('-m','pip','install') + $install)
    Invoke-Checked $python @('-m','pip','check')
}
