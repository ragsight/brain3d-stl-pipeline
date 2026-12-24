@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "STL_IMAGE=brain-stl-builder:latest"

docker info >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Docker Desktop is not running. Please start Docker Desktop first.
  pause
  exit /b 1
)

if not exist "render_longitudinal.py" (
  echo [ERROR] render_longitudinal.py not found in this folder.
  pause
  exit /b 1
)

docker image inspect "%STL_IMAGE%" >nul 2>&1
if errorlevel 1 (
  echo === Building container image ===
  docker build --platform linux/amd64 -t "%STL_IMAGE%" .
  if errorlevel 1 (
    echo [ERROR] Failed to build container.
    pause
    exit /b 1
  )
)

if not exist "fastsurfer_out" mkdir "fastsurfer_out"
if not exist "output" mkdir "output"

if "%~1"=="" (
  docker run --rm --platform linux/amd64 -it ^
    -v "%CD%\render_longitudinal.py:/app/render_longitudinal.py:ro" ^
    -v "%CD%\fastsurfer_out:/fs_out:ro" ^
    -v "%CD%\output:/stl_out" ^
    "%STL_IMAGE%" ^
    /app/render_longitudinal.py --interactive
) else (
  docker run --rm --platform linux/amd64 -it ^
    -v "%CD%\render_longitudinal.py:/app/render_longitudinal.py:ro" ^
    -v "%CD%\fastsurfer_out:/fs_out:ro" ^
    -v "%CD%\output:/stl_out" ^
    "%STL_IMAGE%" ^
    /app/render_longitudinal.py %*
)

if errorlevel 1 (
  echo [ERROR] Longitudinal rendering failed.
)
pause
exit /b 0