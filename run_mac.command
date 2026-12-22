#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

on_exit() {
  local ec=$?
  if [ "$ec" -ne 0 ] && [ "$ec" -ne 130 ] && [ "$ec" -ne 143 ]; then
    echo ""
    echo "[エラー] 処理が中断されました (終了コード: $ec)。上のログを確認してください。"
    if [ -t 0 ]; then
      read -r -p "Enterキーで閉じます..."
    fi
  fi
}
trap on_exit EXIT

if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i -w $$ &
fi

# === 設定 ===
# 実在確認済みタグへ固定
FASTSURFER_IMAGE="${FASTSURFER_IMAGE:-deepmi/fastsurfer:cpu-v2.6.1}"
STL_IMAGE="brain-stl-builder:latest"
VOX_SIZE="1.0"  # 0.7812mm等の端数解像度で起きるFastSurfer v2.6.1のconform不整合を回避
THREADS=4       # RAM 16GB環境で安全。32GB以上なら 6〜8 に増やせます
# ============

mkdir -p input work_nifti fastsurfer_out output

if ! docker info >/dev/null 2>&1; then
  echo "[エラー] Docker Desktop が起動していません。起動してから再実行してください。"
  exit 1
fi

if [ ! -f "./license.txt" ]; then
  echo "[エラー] license.txt が見つかりません。"
  echo "FreeSurfer公式サイトから無料ライセンスを取得し、このフォルダ直下に license.txt として配置してください。"
  exit 1
fi

echo "=== DICOM変換＋STL/動画生成コンテナを確認・更新中（変更なければ数秒） ==="
docker build --platform linux/amd64 -t "$STL_IMAGE" .

# 誤って input/ 直下に .dcm を裸置きしていないかチェック（macOS Bash 3.2 + set -u 安全版）
shopt -s nullglob
HAS_LOOSE_DCM=0
for _dcm in input/*.dcm input/*.DCM; do
  HAS_LOOSE_DCM=1
  break
done
if [ "$HAS_LOOSE_DCM" -eq 1 ]; then
  echo "[警告] input/ フォルダ直下に .dcm ファイルが直接置かれています！"
  echo "DICOMファイルは必ず『症例名のサブフォルダ（例: input/case01/）』の中に入れてください。"
  echo ""
fi

is_fastsurfer_complete() {
  local sid="$1"
  local dir="fastsurfer_out/$sid"
  # 途中中断のロックが残っていれば未完了扱い
  [ -f "$dir/.fastsurfer_running" ] && return 1
  # 左右両方のpial・aseg・T1 が非空で揃っていることを確認
  { [ -s "$dir/surf/lh.pial" ] || [ -s "$dir/surf/lh.pial.T1" ]; } \
    && { [ -s "$dir/surf/rh.pial" ] || [ -s "$dir/surf/rh.pial.T1" ]; } \
    && [ -s "$dir/mri/aparc.DKTatlas+aseg.deep.mgz" ] \
    && { [ -s "$dir/mri/T1.mgz" ] || [ -s "$dir/mri/orig_nu.mgz" ]; }
}

run_stl_only() {
  local sid="$1"
  echo "-> STL・GLB・回転動画データを自動生成中 ($sid)..."
  docker run --rm --platform linux/amd64 \
    -u "$(id -u):$(id -g)" \
    -v "$PWD/fastsurfer_out:/fs_out:ro" \
    -v "$PWD/output:/stl_out" \
    "$STL_IMAGE" \
    /app/generate_stls.py \
    --subject_dir "/fs_out/$sid" \
    --output_dir "/stl_out/$sid"
}

PROCESSED_SIDS="|"

run_case() {
  local sid="$1"
  local nifti_dir="$2"
  local nifti_name="$3"

  echo "-> FastSurfer 状態を確認中 ($sid)..."
  if is_fastsurfer_complete "$sid"; then
    echo "-> FastSurfer解析完了済みのためスキップし、STL・動画生成へ進みます。"
  else
    if [ -f "fastsurfer_out/$sid/.fastsurfer_running" ]; then
      echo "-> 前回の途中中断を検知したため、不完全な解析フォルダを初期化してやり直します。"
      rm -rf "fastsurfer_out/$sid"
    fi
    echo "-> FastSurfer 解析を実行中..."
    mkdir -p "fastsurfer_out/$sid"
    for lock in "fastsurfer_out/$sid/scripts/IsRunning"*; do
      rm -f "$lock"
    done
    touch "fastsurfer_out/$sid/.fastsurfer_running"
    docker run --rm --platform linux/amd64 \
      -u "$(id -u):$(id -g)" \
      -v "$nifti_dir:/data:ro" \
      -v "$PWD/fastsurfer_out:/output" \
      -v "$PWD/license.txt:/fs_license/license.txt:ro" \
      "$FASTSURFER_IMAGE" \
      --fs_license /fs_license/license.txt \
      --t1 "/data/$nifti_name" \
      --sid "$sid" \
      --sd /output \
      --vox_size "$VOX_SIZE" \
      --device cpu \
      --threads "$THREADS" \
      --no_surfreg \
      --no_hypothal
    rm -f "fastsurfer_out/$sid/.fastsurfer_running"
  fi

  run_stl_only "$sid"
  PROCESSED_SIDS="${PROCESSED_SIDS}${sid}|"
}

TOTAL=0

# 1) NIfTIファイル (.nii.gz / .nii) の処理
for f in input/*.nii.gz input/*.nii; do
  fname="$(basename "$f")"
  sid="${fname%.nii.gz}"
  sid="${sid%.nii}"
  if [[ "$PROCESSED_SIDS" == *"|${sid}|"* ]]; then
    echo "[警告] 同名の症例ID '$sid' ($fname) は処理済みのためスキップします。"
    continue
  fi
  TOTAL=$((TOTAL + 1))

  echo ""
  echo "============================================================"
  echo " [NIfTI] 症例処理中: $sid ($fname)"
  echo "============================================================"
  run_case "$sid" "$PWD/input" "$fname"
done

# 2) DICOMフォルダ (input/<症例名>/) の処理
for d in input/*/; do
  d="${d%/}"
  sid="$(basename "$d")"
  [[ "$sid" == .* ]] && continue
  if [[ "$PROCESSED_SIDS" == *"|${sid}|"* ]]; then
    echo "[警告] 同名のNIfTIが処理済みのため、DICOMフォルダ input/$sid/ をスキップします。"
    continue
  fi
  TOTAL=$((TOTAL + 1))

  echo ""
  echo "============================================================"
  echo " [DICOM] 症例処理中: $sid (input/$sid/)"
  echo "============================================================"

  # FastSurfer未完了かつ有効な変換済みNIfTIが無ければ自動変換
  if ! is_fastsurfer_complete "$sid" && [ ! -s "work_nifti/$sid.nii.gz" ]; then
    docker run --rm --platform linux/amd64 \
      -u "$(id -u):$(id -g)" \
      -v "$PWD/input:/in_dicom:ro" \
      -v "$PWD/work_nifti:/work_nifti" \
      "$STL_IMAGE" \
      /app/convert_dicom.py \
      --dicom_dir "/in_dicom/$sid" \
      --output_nifti "/work_nifti/$sid.nii.gz"
  fi

  run_case "$sid" "$PWD/work_nifti" "$sid.nii.gz"
done

# 3) input/ になく fastsurfer_out/ に直接置かれた解析済み症例のSTL・動画生成
for d in fastsurfer_out/*/; do
  d="${d%/}"
  sid="$(basename "$d")"
  [[ "$sid" == .* ]] && continue
  [[ "$PROCESSED_SIDS" == *"|${sid}|"* ]] && continue

  if is_fastsurfer_complete "$sid"; then
    TOTAL=$((TOTAL + 1))
    echo ""
    echo "============================================================"
    echo " [FastSurfer済] STL・動画のみ生成: $sid (fastsurfer_out/$sid/)"
    echo "============================================================"
    run_stl_only "$sid"
  fi
done

if [ "$TOTAL" -eq 0 ]; then
  echo "[案内] input/ に NIfTIファイル（.nii.gz / .nii）または DICOMフォルダ（例: input/case01/）を入れて再実行してください。"
else
  echo ""
  echo "全 ${TOTAL} 症例の処理が完了しました！ output/ フォルダを確認してください。"
fi

if [ -t 0 ]; then
  read -r -p "Enterキーで閉じます..."
fi