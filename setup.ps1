# One-time setup. Everything lands inside this folder; the network is not used afterwards.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location -LiteralPath $root
$free = (Get-Item -LiteralPath $root).PSDrive.Free / 1GB
if ($free -lt 2) { throw ("About 2 GB of free space is needed, only {0:N1} GB left on this drive." -f $free) }

$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    $uv = Join-Path $root '.tools\uv.exe'
    if (-not (Test-Path -LiteralPath $uv)) {
        Write-Host 'Fetching uv into .tools (this folder only)'
        $env:UV_UNMANAGED_INSTALL = Join-Path $root '.tools'
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    }
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.python'
$env:UV_LINK_MODE = 'copy'
$python = Join-Path $root '.venv\Scripts\python.exe'
function Invoke-Step([string]$what, [scriptblock]$run) {
    Write-Host "== $what"
    & $run
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}
# The environment stores absolute paths, so moving or renaming this folder breaks it: rebuild it then.
$works = $false
if (Test-Path -LiteralPath $python) { try { & $python -c 'pass' 2>$null; $works = $LASTEXITCODE -eq 0 } catch { } }
if (-not $works) {
    Invoke-Step 'Python 3.12 (local)' { & $uv python install 3.12 --no-bin }
    Invoke-Step 'Virtual environment' { & $uv venv --clear --python 3.12 --managed-python (Join-Path $root '.venv') }
}
Invoke-Step 'Pinned packages' { & $uv pip install --python $python --require-hashes -r (Join-Path $root 'requirements.lock') }
Invoke-Step 'Model files (about 125 MB, checksummed)' { & $python -m mirror.assets }
Invoke-Step 'Offline self-check' { & $python -m mirror.check }
Write-Host "`nReady. Start with:  .\run.cmd      (without a webcam:  .\run.cmd --demo)"
