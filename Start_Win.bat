@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM === Settings ===
REM Pinned to verified FastSurfer v2.6.1 tags
set "USE_GPU=0"
set "THREADS=4"
set "VOX_SIZE=1.0"
set "FASTSURFER_IMAGE_CPU=deepmi/fastsurfer:cpu-v2.6.1"
set "FASTSURFER_IMAGE_GPU=deepmi/fastsurfer:cu126-v2.6.1"
set "STL_IMAGE=brain-stl-builder:latest"
REM ================

if "%USE_GPU%"=="1" (
  set "FASTSURFER_IMAGE=%FASTSURFER_IMAGE_GPU%"
  set "GPU_FLAG=--gpus all"
  set "DEV_FLAG=auto"
) else (
  set "FASTSURFER_IMAGE=%FASTSURFER_IMAGE_CPU%"
  set "GPU_FLAG="
  set "DEV_FLAG=cpu"
)

docker info >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Docker Desktop is not running. Please start Docker Desktop first.
  pause
  exit /b 1
)

REM --- CLI Direct Dispatch Mode (supports unlimited arguments via shift loop) ---
if "%~1"=="" goto :MAIN_MENU
set "SUBCMD=%~1"
set "REST_ARGS="
shift
:COLLECT_CLI_LOOP
if "%~1"=="" goto :DISPATCH_CLI
if defined REST_ARGS (
  set "REST_ARGS=!REST_ARGS! %1"
) else (
  set "REST_ARGS=%1"
)
shift
goto :COLLECT_CLI_LOOP

:DISPATCH_CLI
if /I "%SUBCMD%"=="1"            (call :CMD_RUN_PIPELINE & exit /b !errorlevel!)
if /I "%SUBCMD%"=="run"          (call :CMD_RUN_PIPELINE & exit /b !errorlevel!)
if /I "%SUBCMD%"=="2"            (call :CMD_VIDEOS_CLI & exit /b !errorlevel!)
if /I "%SUBCMD%"=="videos"       (call :CMD_VIDEOS_CLI & exit /b !errorlevel!)
if /I "%SUBCMD%"=="3"            (call :CMD_PYTHON_TOOL render_longitudinal.py 1 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="longitudinal" (call :CMD_PYTHON_TOOL render_longitudinal.py 1 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="4"            (call :CMD_PYTHON_TOOL generate_stand.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="stand"        (call :CMD_PYTHON_TOOL generate_stand.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="5"            (call :CMD_PYTHON_TOOL generate_melonpan_case.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="melonpan"     (call :CMD_PYTHON_TOOL generate_melonpan_case.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="6"            (call :CMD_PYTHON_TOOL generate_nested_brain.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="nested"       (call :CMD_PYTHON_TOOL generate_nested_brain.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="7"            (call :CMD_PYTHON_TOOL generate_monitor_brain.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="monitor"      (call :CMD_PYTHON_TOOL generate_monitor_brain.py 0 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="b"            (call :ENSURE_STL_IMAGE 1 & exit /b !errorlevel!)
if /I "%SUBCMD%"=="build"        (call :ENSURE_STL_IMAGE 1 & exit /b !errorlevel!)
echo Usage: Start_Win.bat [run^|videos^|longitudinal^|stand^|melonpan^|nested^|monitor^|build] [options...]
echo Run without arguments to open the interactive menu.
exit /b 1

:MAIN_MENU
set "REST_ARGS="
echo.
echo ============================================================
echo  Brain 3D-Printable STL Auto Pipeline (Unified Launcher)
echo ============================================================
echo   [1] MRI Analysis -^> STL / GLB / Basic Spin Media (FastSurfer + STL)
echo   [2] Custom Video / GIF Studio (11 angles, Altar Doors, Hinged Cut)
echo   [3] Longitudinal 3D Atrophy Video / GIF Studio (Multi-timepoint)
echo   [4] Custom Floating Tripod Brain Stand STL (40%% / 100%% / any scale)
echo   [5] Melonpan Brain Case STL Kit (Altar Case + Stand + Pins)
echo   [6] Nested Matryoshka Brain STL (Fits inside Melonpan Case)
echo   [7] Monitor-Top Gallery Brain STL (30%% Whole / 2-Color Cut for Rail)
echo   [b] Rebuild Docker Container Image (when Dockerfile changes)
echo   [q] Quit
echo ============================================================
set "MENU_CHOICE="
set /p "MENU_CHOICE=Select an option: "

if /I "!MENU_CHOICE!"=="q" (
  echo Bye.
  exit /b 0
)

set "LAST_RC=0"
if "!MENU_CHOICE!"=="1" (
  call :CMD_RUN_PIPELINE
  set "LAST_RC=!errorlevel!"
) else if "!MENU_CHOICE!"=="2" (
  call :CMD_VIDEOS_INTERACTIVE
  set "LAST_RC=!errorlevel!"
) else if "!MENU_CHOICE!"=="3" (
  call :CMD_PYTHON_TOOL render_longitudinal.py 1
  set "LAST_RC=!errorlevel!"
) else if "!MENU_CHOICE!"=="4" (
  call :CMD_PYTHON_TOOL generate_stand.py 0
  set "LAST_RC=!errorlevel!"
) else if "!MENU_CHOICE!"=="5" (
  call :CMD_PYTHON_TOOL generate_melonpan_case.py 0
  set "LAST_RC=!errorlevel!"
) else if "!MENU_CHOICE!"=="6" (
  call :CMD_PYTHON_TOOL generate_nested_brain.py 0
  set "LAST_RC=!errorlevel!"
) else if "!MENU_CHOICE!"=="7" (
  call :CMD_PYTHON_TOOL generate_monitor_brain.py 0
  set "LAST_RC=!errorlevel!"
) else if /I "!MENU_CHOICE!"=="b" (
  call :ENSURE_STL_IMAGE 1
  set "LAST_RC=!errorlevel!"
) else (
  echo [INFO] Please enter 1-7, b, or q.
  goto :MAIN_MENU
)

if not "!LAST_RC!"=="0" (
  echo.
  echo [WARNING] Task exited with error code !LAST_RC!.
)
echo.
set "NEXT_ACT="
set /p "NEXT_ACT=Press Enter to return to menu (or type q to quit): "
if /I "!NEXT_ACT!"=="q" exit /b 0
goto :MAIN_MENU

REM ============================================================================
REM Helper Subroutines
REM ============================================================================
:CHECK_SCRIPT
if not exist "scripts\%~1" (
  echo [ERROR] scripts\%~1 not found.
  echo Please make sure Python scripts have been moved into the scripts\ folder.
  exit /b 1
)
exit /b 0

:ENSURE_STL_IMAGE
set "FORCE_BUILD=%~1"
if "%FORCE_BUILD%"=="1" goto :DO_BUILD
docker image inspect "%STL_IMAGE%" >nul 2>&1
if not errorlevel 1 exit /b 0
:DO_BUILD
echo === Checking/updating container image ^(%STL_IMAGE%^) ===
docker build --platform linux/amd64 -t "%STL_IMAGE%" .
if errorlevel 1 (
  echo [ERROR] Failed to build container image.
  exit /b 1
)
exit /b 0

REM ============================================================================
REM [1] Main Pipeline: DICOM/NIfTI -> FastSurfer -> STL / GLB / Spin Media
REM ============================================================================
:CMD_RUN_PIPELINE
call :CHECK_SCRIPT convert_dicom.py || exit /b 1
call :CHECK_SCRIPT generate_stls.py || exit /b 1

if not exist "input" mkdir "input"
if not exist "work_nifti" mkdir "work_nifti"
if not exist "fastsurfer_out" mkdir "fastsurfer_out"
if not exist "output" mkdir "output"

if not exist "license.txt" (
  echo [ERROR] license.txt not found in this folder.
  echo Please obtain a free FreeSurfer license and save it as license.txt here.
  exit /b 1
)

call :ENSURE_STL_IMAGE 1 || exit /b 1

if exist "input\*.dcm" (
  echo [WARNING] Loose .dcm files detected directly in input\ folder.
  echo Please put DICOM files inside a subfolder per case ^(e.g. input\case01\^).
  echo.
)

set /a TOTAL=0
set "PROCESSED_SIDS=|"

REM 1) NIfTI files (.nii.gz / .nii)
for %%F in ("input\*.nii.gz" "input\*.nii") do (
  set "FNAME=%%~nxF"
  set "SID=%%~nxF"
  set "SID=!SID:.nii.gz=!"
  set "SID=!SID:.nii=!"
  call :IS_PROCESSED "!SID!"
  if "!ALREADY_DONE!"=="1" (
    echo [WARNING] Duplicate case ID "!SID!" ^(!FNAME!^) skipped.
  ) else (
    set /a TOTAL+=1
    echo.
    echo ============================================================
    echo  [NIfTI] Processing case: !SID! ^(!FNAME!^)
    echo ============================================================
    call :RUN_CASE "!SID!" "%CD%\input" "!FNAME!"
    if errorlevel 1 exit /b 1
  )
)

REM 2) DICOM folders (input\<case_name>\)
for /d %%D in ("input\*") do (
  set "SID=%%~nxD"
  if not "!SID:~0,1!"=="." (
    call :IS_PROCESSED "!SID!"
    if "!ALREADY_DONE!"=="1" (
      echo [WARNING] Duplicate case ID "!SID!" ^(input\!SID!\^) skipped because NIfTI was already processed.
    ) else (
      set /a TOTAL+=1
      echo.
      echo ============================================================
      echo  [DICOM] Processing case: !SID! ^(input\!SID!\^)
      echo ============================================================

      call :IS_FS_COMPLETE "!SID!"
      set "HAS_NIFTI=0"
      if exist "work_nifti\!SID!.nii.gz" call :CHECK_NONEMPTY "work_nifti\!SID!.nii.gz" HAS_NIFTI
      if "!FS_OK!"=="0" if "!HAS_NIFTI!"=="0" (
        docker run --rm --platform linux/amd64 ^
          -v "%CD%\scripts:/app:ro" ^
          -v "%CD%\input:/in_dicom:ro" ^
          -v "%CD%\work_nifti:/work_nifti" ^
          "%STL_IMAGE%" ^
          /app/convert_dicom.py ^
          --dicom_dir "/in_dicom/!SID!" ^
          --output_nifti "/work_nifti/!SID!.nii.gz"
        if errorlevel 1 (
          echo [ERROR] DICOM conversion failed on !SID!.
          exit /b 1
        )
      )

      call :RUN_CASE "!SID!" "%CD%\work_nifti" "!SID!.nii.gz"
      if errorlevel 1 exit /b 1
    )
  )
)

REM 3) Existing completed FastSurfer folders directly in fastsurfer_out\
for /d %%D in ("fastsurfer_out\*") do (
  set "SID=%%~nxD"
  if not "!SID:~0,1!"=="." (
    call :IS_PROCESSED "!SID!"
    if "!ALREADY_DONE!"=="0" (
      call :IS_FS_COMPLETE "!SID!"
      if "!FS_OK!"=="1" (
        set /a TOTAL+=1
        echo.
        echo ============================================================
        echo  [FastSurfer Done] STL/media only: !SID! ^(fastsurfer_out\!SID!\^)
        echo ============================================================
        call :RUN_STL_ONLY "!SID!"
        if errorlevel 1 exit /b 1
      )
    )
  )
)

if "!TOTAL!"=="0" (
  echo [INFO] Put NIfTI files ^(.nii.gz/.nii^) or DICOM folders ^(e.g. input\case01\^) into "input" and run again.
) else (
  echo.
  echo All !TOTAL! case^(s^) finished. Check the "output" folder.
)
exit /b 0

:IS_PROCESSED
set "ALREADY_DONE=0"
set "TEST_STR=!PROCESSED_SIDS:|%~1|=!"
if /I not "!TEST_STR!"=="!PROCESSED_SIDS!" set "ALREADY_DONE=1"
exit /b 0

:IS_FS_COMPLETE
set "CHK_DIR=fastsurfer_out\%~1"
set "FS_OK=0"
if exist "%CHK_DIR%\.fastsurfer_running" exit /b 0
set "HAS_LH=0"
set "HAS_RH=0"
set "HAS_T1=0"
for %%A in ("%CHK_DIR%\surf\lh.pial" "%CHK_DIR%\surf\lh.pial.T1") do if exist "%%~A" call :CHECK_NONEMPTY "%%~A" HAS_LH
for %%A in ("%CHK_DIR%\surf\rh.pial" "%CHK_DIR%\surf\rh.pial.T1") do if exist "%%~A" call :CHECK_NONEMPTY "%%~A" HAS_RH
for %%A in ("%CHK_DIR%\mri\T1.mgz" "%CHK_DIR%\mri\orig_nu.mgz") do if exist "%%~A" call :CHECK_NONEMPTY "%%~A" HAS_T1
if "!HAS_LH!"=="1" if "!HAS_RH!"=="1" if "!HAS_T1!"=="1" (
  if exist "%CHK_DIR%\mri\aparc.DKTatlas+aseg.deep.mgz" call :CHECK_NONEMPTY "%CHK_DIR%\mri\aparc.DKTatlas+aseg.deep.mgz" FS_OK
)
exit /b 0

:CHECK_NONEMPTY
if "%~z1"=="" exit /b 0
if %~z1 GTR 0 set "%~2=1"
exit /b 0

:RUN_STL_ONLY
set "S_SID=%~1"
echo -^> Generating STL / GLB / spin media ^(%S_SID%^)...
docker run --rm --platform linux/amd64 ^
  -v "%CD%\scripts:/app:ro" ^
  -v "%CD%\fastsurfer_out:/fs_out:ro" ^
  -v "%CD%\output:/stl_out" ^
  "%STL_IMAGE%" ^
  /app/generate_stls.py ^
  --subject_dir "/fs_out/%S_SID%" ^
  --output_dir "/stl_out/%S_SID%"
if errorlevel 1 (
  echo [ERROR] STL/media generation failed on %S_SID%.
  exit /b 1
)
exit /b 0

:RUN_CASE
set "C_SID=%~1"
set "C_DIR=%~2"
set "C_FILE=%~3"

call :IS_FS_COMPLETE "%C_SID%"
if "!FS_OK!"=="1" (
  echo -^> FastSurfer completed output found. Skipping to STL/media generation.
) else (
  if exist "fastsurfer_out\%C_SID%\.fastsurfer_running" (
    echo -^> Incomplete previous run detected. Cleaning folder before retry...
    rmdir /s /q "fastsurfer_out\%C_SID%"
  )
  echo -^> Running FastSurfer...
  if not exist "fastsurfer_out\%C_SID%" mkdir "fastsurfer_out\%C_SID%"
  del /f /q "fastsurfer_out\%C_SID%\scripts\IsRunning*" >nul 2>&1
  type nul > "fastsurfer_out\%C_SID%\.fastsurfer_running"
  docker run --rm --platform linux/amd64 %GPU_FLAG% ^
    -v "%C_DIR%:/data:ro" ^
    -v "%CD%\fastsurfer_out:/output" ^
    -v "%CD%\license.txt:/fs_license/license.txt:ro" ^
    "%FASTSURFER_IMAGE%" ^
    --fs_license /fs_license/license.txt ^
    --t1 "/data/%C_FILE%" ^
    --sid "%C_SID%" ^
    --sd /output ^
    --vox_size %VOX_SIZE% ^
    --device %DEV_FLAG% ^
    --threads %THREADS% ^
    --no_surfreg ^
    --no_hypothal ^
    --allow_root
  if errorlevel 1 (
    echo [ERROR] FastSurfer failed on %C_SID%.
    exit /b 1
  )
  del /f /q "fastsurfer_out\%C_SID%\.fastsurfer_running" >nul 2>&1
)

call :RUN_STL_ONLY "%C_SID%"
if errorlevel 1 exit /b 1
set "PROCESSED_SIDS=!PROCESSED_SIDS!%C_SID%|"
exit /b 0

REM ============================================================================
REM [2] Custom Video / GIF Studio (render_videos.py)
REM ============================================================================
:CMD_VIDEOS_CLI
if not defined REST_ARGS goto :CMD_VIDEOS_INTERACTIVE
call :CHECK_SCRIPT render_videos.py || exit /b 1
call :ENSURE_STL_IMAGE 0 || exit /b 1
if not exist "output" mkdir "output"
docker run --rm --platform linux/amd64 -it ^
  -v "%CD%\scripts:/app:ro" ^
  -v "%CD%\output:/stl_out" ^
  "%STL_IMAGE%" ^
  /app/render_videos.py !REST_ARGS!
exit /b !errorlevel!

:CMD_VIDEOS_INTERACTIVE
call :CHECK_SCRIPT render_videos.py || exit /b 1
call :ENSURE_STL_IMAGE 0 || exit /b 1
if not exist "output" mkdir "output"

for /f "delims==" %%V in ('set CASE_ITEM_ 2^>nul') do set "%%V="
set /a CASE_CNT=0
for /d %%D in ("output\*") do (
  set "SID=%%~nxD"
  if not "!SID:~0,1!"=="." if /I not "!SID!"=="longitudinal" (
    set /a CASE_CNT+=1
    set "CASE_ITEM_!CASE_CNT!=!SID!"
  )
)

if "!CASE_CNT!"=="0" (
  echo [INFO] No generated case folders found in output\.
  echo Please run option [1] first to generate STLs.
  exit /b 0
)

echo.
echo ============================================================
echo  Select a case
echo ============================================================
for /l %%I in (1,1,!CASE_CNT!) do (
  echo   [%%I] !CASE_ITEM_%%I!
)
echo.
set "CASE_IDX=1"
set /p "CASE_IDX=Enter case number (Enter for [1]): "
if "!CASE_IDX!"=="" set "CASE_IDX=1"
set "TARGET_CASE="
call set "TARGET_CASE=%%CASE_ITEM_!CASE_IDX!%%"
if not defined TARGET_CASE (
  echo [ERROR] Invalid case number.
  exit /b 1
)

echo.
echo ============================================================
echo  Select video/GIF presets (space-separated, or all)
echo ============================================================
echo   [1]  cerebellum_spin   (Tilt 22 deg, posterior start)
echo   [2]  vertical_spin     (Vertical 360 deg spin)
echo   [3]  coronal_doors     (Coronal Altar Double-Doors)
echo   [4]  scp_oblique_doors (SCP Oblique Altar Double-Doors)
echo   [5]  coronal_hinge     (Coronal Book-Hinge Open)
echo   [6]  scp_oblique_hinge (SCP Oblique Book-Hinge Open)
echo   [7]  coronal_split     (Coronal Slide Split, 2-tone GM/WM)
echo   [8]  scp_oblique_split (SCP Oblique Slide Split)
echo   [9]  sagittal_split    (Mid-Sagittal Slide Split)
echo   [10] axial_split       (Axial Slide Split)
echo   [11] horizontal_spin   (Standard Horizontal 360 deg spin)
echo   [all] Generate all 11 presets
echo.
set "CHOICE="
set /p "CHOICE=Enter numbers (e.g. 1 3 4 / Enter for 1 3 4): "
if "!CHOICE!"=="" set "CHOICE=1 3 4"

set "PRESETS="
set "HAS_CUT=0"
for %%T in (!CHOICE!) do (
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

if "!PRESETS!"=="" (
  echo [ERROR] No valid presets selected.
  exit /b 1
)

set "EXTRA_ARGS="
if "!HAS_CUT!"=="1" (
  echo.
  set "SWING_ANS="
  set /p "SWING_ANS=Swing left/right after cut? [Y=3D motion / n=static hold] (Y/n): "
  if /I "!SWING_ANS!"=="n" set "EXTRA_ARGS=!EXTRA_ARGS! --no_swing"

  set "FLIP_ANS="
  set /p "FLIP_ANS=Flip kept/door side? [usually N] (y/N): "
  if /I "!FLIP_ANS!"=="y" set "EXTRA_ARGS=!EXTRA_ARGS! --flip_cut"
)

echo.
echo -^> Generating videos/GIFs for "!TARGET_CASE!"...
docker run --rm --platform linux/amd64 ^
  -v "%CD%\scripts:/app:ro" ^
  -v "%CD%\output:/stl_out" ^
  "%STL_IMAGE%" ^
  /app/render_videos.py ^
  --case_dir "/stl_out/!TARGET_CASE!" ^
  --presets !PRESETS! !EXTRA_ARGS!
if errorlevel 1 (
  echo [ERROR] Video rendering failed.
  exit /b 1
)
echo.
echo Done. Check output\!TARGET_CASE!\videos\
exit /b 0

REM ============================================================================
REM [3]-[6] Shared Python Tool Runner (clean branching without nested quotes)
REM ============================================================================
:CMD_PYTHON_TOOL
set "T_SCRIPT=%~1"
set "T_MOUNT_FS=%~2"
call :CHECK_SCRIPT "%T_SCRIPT%" || exit /b 1
call :ENSURE_STL_IMAGE 0 || exit /b 1
if not exist "output" mkdir "output"
if "%T_MOUNT_FS%"=="1" (
  if not exist "fastsurfer_out" mkdir "fastsurfer_out"
  if defined REST_ARGS (
    docker run --rm --platform linux/amd64 -it ^
      -v "%CD%\scripts:/app:ro" ^
      -v "%CD%\fastsurfer_out:/fs_out:ro" ^
      -v "%CD%\output:/stl_out" ^
      "%STL_IMAGE%" ^
      "/app/%T_SCRIPT%" !REST_ARGS!
  ) else (
    docker run --rm --platform linux/amd64 -it ^
      -v "%CD%\scripts:/app:ro" ^
      -v "%CD%\fastsurfer_out:/fs_out:ro" ^
      -v "%CD%\output:/stl_out" ^
      "%STL_IMAGE%" ^
      "/app/%T_SCRIPT%" --interactive
  )
) else (
  if defined REST_ARGS (
    docker run --rm --platform linux/amd64 -it ^
      -v "%CD%\scripts:/app:ro" ^
      -v "%CD%\output:/stl_out" ^
      "%STL_IMAGE%" ^
      "/app/%T_SCRIPT%" !REST_ARGS!
  ) else (
    docker run --rm --platform linux/amd64 -it ^
      -v "%CD%\scripts:/app:ro" ^
      -v "%CD%\output:/stl_out" ^
      "%STL_IMAGE%" ^
      "/app/%T_SCRIPT%" --interactive
  )
)
exit /b !errorlevel!
