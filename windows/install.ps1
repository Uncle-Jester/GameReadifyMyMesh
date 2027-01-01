# Windows PowerShell 5.1 or PowerShell 7. Run from any directory.
[CmdletBinding()]
param(
    [string]$Python,
    [ValidateSet('SeamPrep','SQuadGen','Both')][string]$Model = 'SeamPrep'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if ($Model -eq 'Both') {
    foreach ($name in 'SeamPrep','SQuadGen') {
        & $PSCommandPath -Python $Python -Model $name
    }
    return
}
$folder = if ($Model -eq 'SQuadGen') { 'SQuadGen' } else { 'seamprep' }
$project = Join-Path $root $folder
$venv = Join-Path $project '.venv'
$exe = Join-Path $venv 'Scripts\python.exe'
if ($Model -eq 'SeamPrep') {
    foreach ($file in 'config.json','model.safetensors') {
        $path = Join-Path $project "checkpoints\night\$file"
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Missing $path. Check the project files and run py -3.12 seamprep\unpack.py from the project root."
        }
    }
}

function Invoke-CheckedPython {
    param([string]$Interpreter, [string[]]$Arguments)
    & $Interpreter @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE): $Interpreter $Arguments" }
}

$check = 'import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize > 2**32, sys.version'
if (!(Test-Path -LiteralPath $exe)) {
    if (Test-Path -LiteralPath $venv) { throw "Existing folder has no Windows interpreter: $venv" }
    if (!$Python) {
        $Python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
        if (!(Test-Path -LiteralPath $Python) -and (Get-Command py.exe -ErrorAction SilentlyContinue)) {
            $Python = & py.exe -3.12 -c 'import sys; print(sys.executable)'
        }
    }
    if (!$Python -or !(Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw 'Install Python 3.12 x64 or pass -Python with its full python.exe path.'
    }
    Invoke-CheckedPython $Python @('-I','-c',$check)
    Invoke-CheckedPython $Python @('-I','-m','venv',$venv)
}
Invoke-CheckedPython $exe @('-I','-c',"$check; assert sys.prefix != sys.base_prefix")
$pip = @('-I','-m','pip','--disable-pip-version-check','install','--progress-bar','off')
# Avoid fetching multi-gigabyte direct URLs again on a completed install.
$versions = & $exe -I -m pip --disable-pip-version-check list --format=json | ConvertFrom-Json
$installed = @{}
foreach ($package in $versions) { $installed[$package.name] = $package.version }
$missing = 'rocm','rocm-sdk-core','rocm-sdk-devel','rocm-sdk-libraries-custom' |
    Where-Object { $installed[$_] -ne '7.2.1' }
if ($missing -or $installed['torch'] -ne '2.9.1+rocm7.2.1') {
    Invoke-CheckedPython $exe ($pip + @('-r',"$PSScriptRoot\rocm.txt"))
}
$deps = @('-r',"$project\rocm\requirements.txt")
if ($Model -eq 'SQuadGen') {
    if ($installed['torchvision'] -ne '0.24.1+rocm7.2.1') {
        $deps += 'https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl'
    }
} else {
    $deps += @('-e',"$project\code")
}
Invoke-CheckedPython $exe ($pip + $deps)
Invoke-CheckedPython $exe @('-I','-m','pip','check')
Invoke-CheckedPython $exe @('-I',"$project\rocm\check_gpu.py")
if ($Model -eq 'SQuadGen') {
    Invoke-CheckedPython $exe @('-I',"$project\rocm\download_checkpoints.py")
    & "$PSScriptRoot\build-quadtools.ps1" -CMake "$venv\Scripts\cmake.exe"
    Invoke-CheckedPython $exe @('-I','-c','import pymeshlab, torchvision, torchdiffeq, timm')
} else {
    Invoke-CheckedPython $exe @('-I',"$PSScriptRoot\check_seamprep.py")
}
$config = Join-Path $env:LOCALAPPDATA 'MeshPrep'
New-Item -ItemType Directory -Force -Path $config | Out-Null
Set-Content -LiteralPath "$config\project.txt" -Value $root -Encoding UTF8
Write-Host "${Model} ready: $exe"
Write-Host "Mesh Prep project for desktop Blender launches: $root"
