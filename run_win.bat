@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM === Settings ===
set "USE_GPU=0"
set "THREADS=4"
set "STL_IMAGE=brain-stl-builder:latest"
REM ================

if "%USE_GPU%"=="1" (
  set "FASTSURFER_IMAGE=deepmi/fastsurfer:latest"
  set "GPU_FLAG=--gpus all"
  set "DEV_FLAG=auto"
) else (
  set "FASTSURFER_IMAGE=deepmi/fastsurfer:cpu-latest"
  set "GPU_FLAG="
  set "DEV_FLAG=cpu"
)

if not exist "input" mkdir "input"
if not exist "work_nifti" mkdir "work_nifti"
if not exist "fastsurfer_out" mkdir "fastsurfer_out"
if not exist "output" mkdir "output"

docker info >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Docker Desktop is not running. Please start Docker Desktop first.
  pause
  exit /b 1
)

if not exist "license.txt" (
  echo [ERROR] license.txt not found in this folder.
  echo Please obtain a free FreeSurfer license and save it as license.txt here.
  pause
  exit /b 1
)

docker image inspect "%STL_IMAGE%" >nul 2>&1
if errorlevel 1 (
  echo === First-time setup: Building DICOM + STL container image ===
  docker build --platform linux/amd64 -t "%STL_IMAGE%" .
  if errorlevel 1 (
    echo [ERROR] Failed to build container.
    pause
    exit /b 1
  )
)

if exist "input\*.dcm" (
  echo [WARNING] Loose .dcm files detected directly in input\ folder!
  echo Please put DICOM files inside a subfolder per case ^(e.g. input\case01\^).
  echo.
)

set /a TOTAL=0

REM 1) NIfTI files (.nii.gz / .nii)
for %%F in ("input\*.nii.gz" "input\*.nii") do (
  set "FNAME=%%~nxF"
  set "SID=%%~nxF"
  set "SID=!SID:.nii.gz=!"
  set "SID=!SID:.nii=!"
  set /a TOTAL+=1

  echo.
  echo ============================================================
  echo  [NIfTI] Processing case: !SID! ^(!FNAME!^)
  echo ============================================================
  call :RUN_CASE "!SID!" "%CD%\input" "!FNAME!"
  if errorlevel 1 (
    pause
    exit /b 1
  )
)

REM 2) DICOM folders (input\<case_name>\)
for /d %%D in ("input\*") do (
  set "SID=%%~nxD"
  if not "!SID:~0,1!"=="." (
    set /a TOTAL+=1

    echo.
    echo ============================================================
    echo  [DICOM] Processing case: !SID! ^(input\!SID!\^)
    echo ============================================================

    set "NEED_CONV=1"
    if exist "fastsurfer_out\!SID!\surf\lh.pial" set "NEED_CONV=0"
    if exist "fastsurfer_out\!SID!\surf\lh.pial.T1" set "NEED_CONV=0"
    if exist "work_nifti\!SID!.nii.gz" set "NEED_CONV=0"

    if "!NEED_CONV!"=="1" (
      docker run --rm --platform linux/amd64 ^
        -v "%CD%\input:/in_dicom:ro" ^
        -v "%CD%\work_nifti:/work_nifti" ^
        "%STL_IMAGE%" ^
        /app/convert_dicom.py ^
        --dicom_dir "/in_dicom/!SID!" ^
        --output_nifti "/work_nifti/!SID!.nii.gz"
      if errorlevel 1 (
        echo [ERROR] DICOM conversion failed on !SID!.
        pause
        exit /b 1
      )
    )

    call :RUN_CASE "!SID!" "%CD%\work_nifti" "!SID!.nii.gz"
    if errorlevel 1 (
      pause
      exit /b 1
    )
  )
)

if "%TOTAL%"=="0" (
  echo [INFO] Put NIfTI files ^(.nii.gz/.nii^) or DICOM folders ^(e.g. input\case01\^) into "input" and run again.
) else (
  echo.
  echo All %TOTAL% case^(s^) finished! Check the "output" folder.
)
pause
exit /b 0

:RUN_CASE
set "C_SID=%~1"
set "C_DIR=%~2"
set "C_FILE=%~3"

set "HAS_PIAL=0"
if exist "fastsurfer_out\%C_SID%\surf\lh.pial" set "HAS_PIAL=1"
if exist "fastsurfer_out\%C_SID%\surf\lh.pial.T1" set "HAS_PIAL=1"

if "!HAS_PIAL!"=="1" if exist "fastsurfer_out\%C_SID%\mri\aparc.DKTatlas+aseg.deep.mgz" (
  echo -^> FastSurfer output found. Skipping to STL generation.
) else (
  echo -^> Running FastSurfer...
  docker run --rm --platform linux/amd64 %GPU_FLAG% ^
    -v "%C_DIR%:/data:ro" ^
    -v "%CD%\fastsurfer_out:/output" ^
    -v "%CD%\license.txt:/fs_license/license.txt:ro" ^
    "%FASTSURFER_IMAGE%" ^
    --fs_license /fs_license/license.txt ^
    --t1 "/data/%C_FILE%" ^
    --sid "%C_SID%" ^
    --sd /output ^
    --device %DEV_FLAG% ^
    --threads %THREADS% ^
    --no_surfreg ^
    --no_hypothal ^
    --allow_root
  if errorlevel 1 (
    echo [ERROR] FastSurfer failed on %C_SID%.
    exit /b 1
  )
)

echo -^> Generating STL files...
docker run --rm --platform linux/amd64 ^
  -v "%CD%\fastsurfer_out:/fs_out:ro" ^
  -v "%CD%\output:/stl_out" ^
  "%STL_IMAGE%" ^
  /app/generate_stls.py ^
  --subject_dir "/fs_out/%C_SID%" ^
  --output_dir "/stl_out/%C_SID%"
if errorlevel 1 (
  echo [ERROR] STL generation failed on %C_SID%.
  exit /b 1
)
exit /b 0