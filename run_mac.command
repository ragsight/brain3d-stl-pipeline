#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
caffeinate -i -w $$ &

# === 設定 ===
FASTSURFER_IMAGE="deepmi/fastsurfer:cpu-latest"
STL_IMAGE="brain-stl-builder:latest"
THREADS=4   # RAM 16GB環境で安全。32GB以上なら 6〜8 に増やせます
# ============

mkdir -p input work_nifti fastsurfer_out output

if ! docker info >/dev/null 2>&1; then
  echo "[エラー] Docker Desktop が起動していません。起動してから再実行してください。"
  read -p "Enterキーで終了..."
  exit 1
fi

if [ ! -f "./license.txt" ]; then
  echo "[エラー] license.txt が見つかりません。"
  echo "FreeSurfer公式サイトから無料ライセンスを取得し、このフォルダ直下に license.txt として配置してください。"
  read -p "Enterキーで終了..."
  exit 1
fi

if ! docker image inspect "$STL_IMAGE" >/dev/null 2>&1; then
  echo "=== 初回セットアップ: DICOM変換＋STL生成コンテナをビルド中（1〜2分） ==="
  docker build --platform linux/amd64 -t "$STL_IMAGE" .
fi

# 誤って input/ 直下に .dcm を裸置きしていないかチェック
shopt -s nullglob
LOOSE_DCMS=(input/*.dcm input/*.DCM)
if [ ${#LOOSE_DCMS[@]} -gt 0 ]; then
  echo "[警告] input/ フォルダ直下に .dcm ファイルが直接置かれています！"
  echo "DICOMファイルは必ず『症例名のサブフォルダ（例: input/case01/）』の中に入れてください。"
  echo ""
fi

run_case() {
  local sid="$1"
  local nifti_dir="$2"
  local nifti_name="$3"

  echo "-> FastSurfer 状態を確認中 ($sid)..."
  if { [ -f "fastsurfer_out/$sid/surf/lh.pial" ] || [ -f "fastsurfer_out/$sid/surf/lh.pial.T1" ]; } \
     && [ -f "fastsurfer_out/$sid/mri/aparc.DKTatlas+aseg.deep.mgz" ]; then
    echo "-> FastSurfer解析済みのためスキップし、STL生成へ進みます。"
  else
    echo "-> FastSurfer 解析を実行中..."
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
      --device cpu \
      --threads "$THREADS" \
      --no_surfreg \
      --no_hypothal
  fi

  echo "-> STL データを自動生成中..."
  docker run --rm --platform linux/amd64 \
    -u "$(id -u):$(id -g)" \
    -v "$PWD/fastsurfer_out:/fs_out:ro" \
    -v "$PWD/output:/stl_out" \
    "$STL_IMAGE" \
    /app/generate_stls.py \
    --subject_dir "/fs_out/$sid" \
    --output_dir "/stl_out/$sid"
}

TOTAL=0

# 1) NIfTIファイル (.nii.gz / .nii) の処理
for f in input/*.nii.gz input/*.nii; do
  fname="$(basename "$f")"
  sid="${fname%.nii.gz}"
  sid="${sid%.nii}"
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
  TOTAL=$((TOTAL + 1))

  echo ""
  echo "============================================================"
  echo " [DICOM] 症例処理中: $sid (input/$sid/)"
  echo "============================================================"

  # FastSurfer未完了かつ変換済みNIfTIが無ければ自動変換
  if ! { [ -f "fastsurfer_out/$sid/surf/lh.pial" ] || [ -f "fastsurfer_out/$sid/surf/lh.pial.T1" ]; } \
     && [ ! -f "work_nifti/$sid.nii.gz" ]; then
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

if [ "$TOTAL" -eq 0 ]; then
  echo "[案内] input/ に NIfTIファイル（.nii.gz / .nii）または DICOMフォルダ（例: input/case01/）を入れて再実行してください。"
else
  echo ""
  echo "全 ${TOTAL} 症例の処理が完了しました！ output/ フォルダを確認してください。"
fi

read -p "Enterキーで閉じます..."
