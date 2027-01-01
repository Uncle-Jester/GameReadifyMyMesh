@echo off
setlocal
for %%I in ("%~dp0..") do set "MESH_PREP_ROOT=%%~fI"
set "BLENDER=%ProgramFiles%\Blender Foundation\Blender 5.2\blender.exe"
if not "%~1"=="" set "BLENDER=%~f1"
if not exist "%BLENDER%" (
    echo Pass the full path to blender.exe as the first argument.
    pause
    exit /b 1
)
start "" "%BLENDER%"
