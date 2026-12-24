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

if not exist "generate_melonpan_case.py" (
  echo [ERROR] generate_melonpan_case.py not found in this folder.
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

if not exist "output" mkdir "output"

if "%~1"=="" (
  docker run --rm --platform linux/amd64 -it ^
    -v "%CD%\generate_melonpan_case.py:/app/generate_melonpan_case.py:ro" ^
    -v "%CD%\output:/stl_out" ^
    "%STL_IMAGE%" ^
    /app/generate_melonpan_case.py --interactive
) else (
  docker run --rm --platform linux/amd64 -it ^
    -v "%CD%\generate_melonpan_case.py:/app/generate_melonpan_case.py:ro" ^
    -v "%CD%\output:/stl_out" ^
    "%STL_IMAGE%" ^
    /app/generate_melonpan_case.py %*
)

if errorlevel 1 (
  echo [ERROR] Melonpan case generation failed.
)
pause
exit /b 0
