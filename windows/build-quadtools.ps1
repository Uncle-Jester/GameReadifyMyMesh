param([string]$CMake = 'cmake.exe')
$ErrorActionPreference = 'Stop'
$src = Join-Path (Split-Path -Parent $PSScriptRoot) 'SQuadGen\QuadTools'
$build = Join-Path $src 'build'
& $CMake -S $src -B $build -A x64 "-DCMAKE_VS_GLOBALS=UseMultiToolTask=true;EnforceProcessCountAcrossBuilds=true;CL_MPCount=4"
if ($LASTEXITCODE) { throw 'QuadTools configuration failed. Check Visual Studio C++ tools and the Windows SDK.' }
& $CMake --build $build --config Release --target QuadExtraction QuadQuality --parallel 4
if ($LASTEXITCODE) { throw 'QuadTools build failed.' }
foreach ($tool in 'QuadExtraction','QuadQuality') {
    & "$build\Release\$tool.exe" --help | Out-Null
    if ($LASTEXITCODE) { throw "Cannot run $tool.exe" }
}
