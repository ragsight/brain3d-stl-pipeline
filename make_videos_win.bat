@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "STL_IMAGE=brain-stl-builder:latest"

docker info >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Docker Desktop is not running. Please start Docker Desktop first.
  pause
  exit /b 1
)

if not exist "render_videos.py" (
  echo [ERROR] render_videos.py not found in this folder.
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

set /a CNT=0
for /d %%D in ("output\*") do (
  set "SID=%%~nxD"
  if not "!SID:~0,1!"=="." (
    if /i not "!SID!"=="longitudinal" (
      set /a CNT+=1
      set "CASE_!CNT!=!SID!"
    )
  )
)

if "%CNT%"=="0" (
  echo [INFO] No case folders found in "output". Please run run_win.bat first.
  pause
  exit /b 0
)

echo ============================================================
echo  Select case folder
echo ============================================================
for /L %%I in (1,1,%CNT%) do (
  echo   [%%I] !CASE_%%I!
)
echo.
set "CASE_IDX=1"
set /p "CASE_IDX=Enter case number (default 1): "
if not defined CASE_!CASE_IDX! (
  echo [ERROR] Invalid selection.
  pause
  exit /b 1
)
set "TARGET_CASE=!CASE_%CASE_IDX%!"

echo.
echo ============================================================
echo  Select videos/GIFs to render (space-separated, e.g. 1 3 4)
echo  * Auto head roll/yaw leveling is enabled for all presets
echo ============================================================
echo   [1]  Cerebellum tilt spin (22 deg forward tilt, posterior start)
echo   [2]  Vertical 360 spin (anterior -^> inferior/cerebellum -^> posterior -^> superior)
echo   [3]  Coronal double-doors (anterior midline split, altar-style open)
echo   [4]  SCP oblique coronal double-doors (altar-style open)
echo   [5]  Coronal book-open hinge (2-part side hinge)
echo   [6]  SCP oblique coronal book-open hinge
echo   [7]  Coronal slide split (anterior slide-out, 2-tone GM/WM)
echo   [8]  SCP oblique coronal slide split (2-tone GM/WM)
echo   [9]  Sagittal slide split (midline 2-tone GM/WM)
echo   [10] Axial slide split (horizontal 2-tone GM/WM)
echo   [11] Standard horizontal 360 spin
echo   [all] Render all presets
echo.
set "CHOICE=1 3 4"
set /p "CHOICE=Enter numbers (default 1 3 4): "

set "PRESETS="
set "HAS_CUT=0"
for %%T in (%CHOICE%) do (
  if "%%T"=="1" set "PRESETS=!PRESETS! cerebellum_spin"
  if "%%T"=="2" set "PRESETS=!PRESETS! vertical_spin"
  if "%%T"=="3" (set "PRESETS=!PRESETS! coronal_doors" & set "HAS_CUT=1")
  if "%%T"=="4" (set "PRESETS=!PRESETS! scp_oblique_doors" & set "HAS_CUT=1")
  if "%%T"=="5" (set "PRESETS=!PRESETS! coronal_hinge" & set "HAS_CUT=1")
  if "%%T"=="6" (set "PRESETS=!PRESETS! scp_oblique_hinge" & set "HAS_CUT=1")
  if "%%T"=="7" (set "PRESETS=!PRESETS! coronal_split" & set "HAS_CUT=1")
  if "%%T"=="8" (set "PRESETS=!PRESETS! scp_oblique_split" & set "HAS_CUT=1")
  if "%%T"=="9" (set "PRESETS=!PRESETS! sagittal_split" & set "HAS_CUT=1")
  if "%%T"=="10" (set "PRESETS=!PRESETS! axial_split" & set "HAS_CUT=1")
  if "%%T"=="11" set "PRESETS=!PRESETS! horizontal_spin"
  if /I "%%T"=="all" (set "PRESETS=all" & set "HAS_CUT=1")
)

if "%PRESETS%"=="" (
  echo [ERROR] No valid preset selected.
  pause
  exit /b 1
)

set "EXTRA_ARGS="
if not "%HAS_CUT%"=="1" goto RUN_RENDER

echo.
set "SWING_ANS=Y"
set /p "SWING_ANS=Swing left/right after opening? [Y=3D depth / n=static hold] (Y/n): "
if /I "%SWING_ANS%"=="n" set "EXTRA_ARGS=!EXTRA_ARGS! --no_swing"

set "FLIP_ANS=N"
set /p "FLIP_ANS=Flip kept/door side (or hinge side)? [Default N recommended] (y/N): "
if /I "%FLIP_ANS%"=="y" set "EXTRA_ARGS=!EXTRA_ARGS! --flip_cut"

:RUN_RENDER
echo.
echo -^> Rendering videos/GIFs for "%TARGET_CASE%"...
docker run --rm --platform linux/amd64 ^
  -v "%CD%\render_videos.py:/app/render_videos.py:ro" ^
  -v "%CD%\output:/stl_out" ^
  "%STL_IMAGE%" ^
  /app/render_videos.py ^
  --case_dir "/stl_out/%TARGET_CASE%" ^
  --presets %PRESETS% %EXTRA_ARGS%

if errorlevel 1 (
  echo [ERROR] Rendering failed.
  pause
  exit /b 1
)

echo.
echo Done! Check "output\%TARGET_CASE%\videos\".
pause
exit /b 0