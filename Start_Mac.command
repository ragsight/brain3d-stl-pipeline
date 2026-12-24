#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# === 設定 ===
FASTSURFER_IMAGE="${FASTSURFER_IMAGE:-deepmi/fastsurfer:cpu-v2.6.1}"
STL_IMAGE="brain-stl-builder:latest"
VOX_SIZE="1.0"  # 0.7812mm等の端数解像度で起きるFastSurfer v2.6.1のconform不整合を回避
THREADS=4       # RAM 16GB環境で安全。32GB以上なら 6〜8 に増やせます
# ============

CAF_PID=""

cleanup() {
  local ec=$?
  if [ -n "$CAF_PID" ]; then
    kill "$CAF_PID" 2>/dev/null || true
    CAF_PID=""
  fi
  if [ "$ec" -ne 0 ] && [ "$ec" -ne 130 ] && [ "$ec" -ne 143 ]; then
    echo ""
    echo "[エラー] 処理が中断されました (終了コード: $ec)。上のログを確認してください。"
    if [ -t 0 ]; then
      read -r -p "Enterキーで閉じます..."
    fi
  fi
}
trap cleanup EXIT

check_docker() {
  if ! docker info >/dev/null 2>&1; then
    echo "[エラー] Docker Desktop が起動していません。起動してから再実行してください。"
    exit 1
  fi
}

check_script() {
  local name="$1"
  if [ ! -f "./scripts/$name" ]; then
    echo "[エラー] scripts/$name が見つかりません。"
    echo "Pythonスクリプトを scripts/ フォルダへ移動済みか確認してください。"
    return 1
  fi
  return 0
}

ensure_stl_image() {
  local force_build="${1:-0}"
  if [ "$force_build" = "1" ] || ! docker image inspect "$STL_IMAGE" >/dev/null 2>&1; then
    echo "=== コンテナイメージ ($STL_IMAGE) を確認・更新中 ==="
    docker build --platform linux/amd64 -t "$STL_IMAGE" .
  fi
}

get_tty_flags() {
  if [ -t 0 ]; then
    echo "-it"
  else
    echo "-i"
  fi
}

# ------------------------------------------------------------------------------
# [1] メインパイプライン: DICOM/NIfTI -> FastSurfer -> STL・GLB・基本回転動画
# ------------------------------------------------------------------------------
is_fastsurfer_complete() {
  local sid="$1"
  local dir="fastsurfer_out/$sid"
  [ -f "$dir/.fastsurfer_running" ] && return 1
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
    -v "$PWD/scripts:/app:ro" \
    -v "$PWD/fastsurfer_out:/fs_out:ro" \
    -v "$PWD/output:/stl_out" \
    "$STL_IMAGE" \
    /app/generate_stls.py \
    --subject_dir "/fs_out/$sid" \
    --output_dir "/stl_out/$sid"
}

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

cmd_run_pipeline() {
  check_script "convert_dicom.py" || return 1
  check_script "generate_stls.py" || return 1

  mkdir -p input work_nifti fastsurfer_out output

  if [ ! -f "./license.txt" ]; then
    echo "[エラー] license.txt が見つかりません。"
    echo "FreeSurfer公式サイトから無料ライセンスを取得し、このフォルダ直下に license.txt として配置してください。"
    return 1
  fi

  if command -v caffeinate >/dev/null 2>&1 && [ -z "$CAF_PID" ]; then
    caffeinate -i -w $$ &
    CAF_PID=$!
  fi

  ensure_stl_image 1

  shopt -s nullglob
  local HAS_LOOSE_DCM=0
  local _dcm
  for _dcm in input/*.dcm input/*.DCM; do
    HAS_LOOSE_DCM=1
    break
  done
  if [ "$HAS_LOOSE_DCM" -eq 1 ]; then
    echo "[警告] input/ フォルダ直下に .dcm ファイルが直接置かれています！"
    echo "DICOMファイルは必ず『症例名のサブフォルダ（例: input/case01/）』の中に入れてください。"
    echo ""
  fi

  PROCESSED_SIDS="|"
  local TOTAL=0
  local f fname sid d

  # 1) NIfTIファイル (.nii.gz / .nii)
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

  # 2) DICOMフォルダ (input/<症例名>/)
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

    if ! is_fastsurfer_complete "$sid" && [ ! -s "work_nifti/$sid.nii.gz" ]; then
      docker run --rm --platform linux/amd64 \
        -u "$(id -u):$(id -g)" \
        -v "$PWD/scripts:/app:ro" \
        -v "$PWD/input:/in_dicom:ro" \
        -v "$PWD/work_nifti:/work_nifti" \
        "$STL_IMAGE" \
        /app/convert_dicom.py \
        --dicom_dir "/in_dicom/$sid" \
        --output_nifti "/work_nifti/$sid.nii.gz"
    fi

    run_case "$sid" "$PWD/work_nifti" "$sid.nii.gz"
  done

  # 3) input/ になく fastsurfer_out/ に直接置かれた解析済み症例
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

  if [ -n "$CAF_PID" ]; then
    kill "$CAF_PID" 2>/dev/null || true
    CAF_PID=""
  fi

  if [ "$TOTAL" -eq 0 ]; then
    echo "[案内] input/ に NIfTIファイル（.nii.gz / .nii）または DICOMフォルダ（例: input/case01/）を入れて再実行してください。"
  else
    echo ""
    echo "全 ${TOTAL} 症例の処理が完了しました！ output/ フォルダを確認してください。"
  fi
}

# ------------------------------------------------------------------------------
# [2] カスタム動画・GIFスタジオ (render_videos.py)
# ------------------------------------------------------------------------------
cmd_videos() {
  check_script "render_videos.py" || return 1
  ensure_stl_image 0
  mkdir -p output

  if [ "$#" -gt 0 ]; then
    local tty_flags
    tty_flags="$(get_tty_flags)"
    docker run --rm --platform linux/amd64 $tty_flags \
      -u "$(id -u):$(id -g)" \
      -v "$PWD/scripts:/app:ro" \
      -v "$PWD/output:/stl_out" \
      "$STL_IMAGE" \
      /app/render_videos.py "$@"
    return $?
  fi

  shopt -s nullglob
  local CASES=()
  local d sid
  for d in output/*/; do
    d="${d%/}"
    sid="$(basename "$d")"
    [[ "$sid" == .* || "$sid" == "longitudinal" ]] && continue
    CASES+=("$sid")
  done

  if [ "${#CASES[@]}" -eq 0 ]; then
    echo "[案内] output/ 内に生成済みの症例フォルダがありません。"
    echo "先にメニュー [1] でSTLを生成してください。"
    return 0
  fi

  echo ""
  echo "============================================================"
  echo " 対象症例を選んでください"
  echo "============================================================"
  local i=1 c
  for c in "${CASES[@]}"; do
    echo "  [$i] $c"
    i=$((i + 1))
  done
  echo ""
  local CASE_IDX
  read -r -p "症例番号を入力 (Enterで [1]): " CASE_IDX
  CASE_IDX="${CASE_IDX:-1}"
  if ! [[ "$CASE_IDX" =~ ^[0-9]+$ ]] || [ "$CASE_IDX" -lt 1 ] || [ "$CASE_IDX" -gt "${#CASES[@]}" ]; then
    echo "[エラー] 無効な番号です。"
    return 1
  fi
  local TARGET_CASE="${CASES[$((CASE_IDX - 1))]}"

  echo ""
  echo "============================================================"
  echo " 作成する動画・GIFを選んでください（スペース区切りで複数可）"
  echo " ※全プリセットでMRIの左右傾き・首振りを自動水平補正します"
  echo "============================================================"
  echo "  [1]  小脳萎縮観察（前傾22°＋後方スタート水平回転）"
  echo "  [2]  縦360度回転（前面→脳底/小脳→後面→頭頂）"
  echo "  [3]  冠状断 仏壇開き（前方2分割・両開きで中央断面を正面表示）"
  echo "  [4]  上小脳脚 斜め冠状断 仏壇開き（前方2分割・両開き）"
  echo "  [5]  冠状断 本型観音開き（前後2面が左右へ開く）"
  echo "  [6]  上小脳脚 斜め冠状断 本型観音開き"
  echo "  [7]  冠状断 スライド半割（前側退避・2色断面＋脳室空洞）"
  echo "  [8]  上小脳脚 斜め冠状断 スライド半割（2色断面）"
  echo "  [9]  矢状断 スライド半割（正中2色断面）"
  echo "  [10] 軸位断（水平断）スライド半割（2色断面）"
  echo "  [11] 標準 水平360度回転"
  echo "  [all] 上記すべて一括生成"
  echo ""
  local CHOICE
  read -r -p "番号を入力 (例: 1 3 4 / Enterで 1 3 4): " CHOICE
  CHOICE="${CHOICE:-1 3 4}"

  local PRESETS=()
  local HAS_CUT=0
  local token
  for token in $CHOICE; do
    case "$token" in
      1) PRESETS+=("cerebellum_spin") ;;
      2) PRESETS+=("vertical_spin") ;;
      3) PRESETS+=("coronal_doors"); HAS_CUT=1 ;;
      4) PRESETS+=("scp_oblique_doors"); HAS_CUT=1 ;;
      5) PRESETS+=("coronal_hinge"); HAS_CUT=1 ;;
      6) PRESETS+=("scp_oblique_hinge"); HAS_CUT=1 ;;
      7) PRESETS+=("coronal_split"); HAS_CUT=1 ;;
      8) PRESETS+=("scp_oblique_split"); HAS_CUT=1 ;;
      9) PRESETS+=("sagittal_split"); HAS_CUT=1 ;;
      10) PRESETS+=("axial_split"); HAS_CUT=1 ;;
      11) PRESETS+=("horizontal_spin") ;;
      all|ALL) PRESETS=("all"); HAS_CUT=1; break ;;
      *) echo "[警告] 不明な入力 '$token' をスキップしました。" ;;
    esac
  done

  if [ "${#PRESETS[@]}" -eq 0 ]; then
    echo "[エラー] 有効なプリセットが選択されませんでした。"
    return 1
  fi

  local EXTRA_ARGS=()
  if [ "$HAS_CUT" -eq 1 ]; then
    echo ""
    local SWING_ANS FLIP_ANS
    read -r -p "断面露出後に左右スイングしますか？ [Y=立体感強調(note向け) / n=正面静止(学会・左右差比較向け)] (Y/n): " SWING_ANS
    if [[ "$SWING_ANS" == "n" || "$SWING_ANS" == "N" ]]; then
      EXTRA_ARGS+=("--no_swing")
    fi

    read -r -p "残す側／扉側（または蝶番側）を反転しますか？ [通常は N 推奨] (y/N): " FLIP_ANS
    if [[ "$FLIP_ANS" == "y" || "$FLIP_ANS" == "Y" ]]; then
      EXTRA_ARGS+=("--flip_cut")
    fi
  fi

  echo ""
  echo "-> 症例 '$TARGET_CASE' の動画・GIFを生成します..."
  docker run --rm --platform linux/amd64 \
    -u "$(id -u):$(id -g)" \
    -v "$PWD/scripts:/app:ro" \
    -v "$PWD/output:/stl_out" \
    "$STL_IMAGE" \
    /app/render_videos.py \
    --case_dir "/stl_out/$TARGET_CASE" \
    --presets "${PRESETS[@]}" \
    "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

  echo ""
  echo "完了しました！ output/${TARGET_CASE}/videos/ を確認してください。"
}

# ------------------------------------------------------------------------------
# [3]〜[6] 共通の対話/CLIツール実行関数
# ------------------------------------------------------------------------------
cmd_python_tool() {
  local script_name="$1"
  local mount_fs="$2"
  shift 2

  check_script "$script_name" || return 1
  ensure_stl_image 0
  mkdir -p output
  if [ "$mount_fs" = "1" ]; then
    mkdir -p fastsurfer_out
  fi

  local tty_flags
  tty_flags="$(get_tty_flags)"

  local DOCKER_ARGS=(
    --rm --platform linux/amd64 $tty_flags
    -u "$(id -u):$(id -g)"
    -v "$PWD/scripts:/app:ro"
    -v "$PWD/output:/stl_out"
  )
  if [ "$mount_fs" = "1" ]; then
    DOCKER_ARGS+=(-v "$PWD/fastsurfer_out:/fs_out:ro")
  fi

  if [ "$#" -gt 0 ]; then
    docker run "${DOCKER_ARGS[@]}" "$STL_IMAGE" "/app/$script_name" "$@"
  else
    docker run "${DOCKER_ARGS[@]}" "$STL_IMAGE" "/app/$script_name" --interactive
  fi
}

# ------------------------------------------------------------------------------
# エントリーポイント: CLI直指定モード または 対話統合メニューモード
# ------------------------------------------------------------------------------
check_docker

if [ "$#" -gt 0 ]; then
  SUBCMD="$1"
  shift
  case "$SUBCMD" in
    1|run)
      cmd_run_pipeline
      ;;
    2|videos)
      cmd_videos "$@"
      ;;
    3|longitudinal)
      cmd_python_tool "render_longitudinal.py" 1 "$@"
      ;;
    4|stand)
      cmd_python_tool "generate_stand.py" 0 "$@"
      ;;
    5|melonpan)
      cmd_python_tool "generate_melonpan_case.py" 0 "$@"
      ;;
    6|nested)
      cmd_python_tool "generate_nested_brain.py" 0 "$@"
      ;;
    7|monitor)
      cmd_python_tool "generate_monitor_brain.py" 0 "$@"
      ;;
    b|build)
      ensure_stl_image 1
      ;;
    *)
      echo "使い方: $0 [run|videos|longitudinal|stand|melonpan|nested|monitor|build] [各ツールへのオプション...]"
      echo "引数なしで実行すると対話メニューが起動します。"
      exit 1
      ;;
  esac
  exit 0
fi

# 対話統合メニュー（連続実行対応）
while true; do
  echo ""
  echo "============================================================"
  echo " Brain 3D-Printable STL Auto Pipeline (統合ランチャー)"
  echo "============================================================"
  echo "  [1] MRI解析 → STL・GLB・基本回転動画の一括生成 (FastSurfer + STL)"
  echo "  [2] カスタム動画・GIFスタジオ (11種アングル・仏壇開き・観音開き)"
  echo "  [3] 経時萎縮 3D動画・GIFスタジオ (同一患者の複数時点比較)"
  echo "  [4] 専用フローティング台座 STL生成 (40%縮小・100%実寸など任意対応)"
  echo "  [5] 仏壇開きメロンパン入れ STL一式生成 (ケース＋スタンド＋ピン)"
  echo "  [6] マトリョーシカ入れ子脳 STL生成 (メロンパン入れ内部専用)"
  echo "  [7] モニター上ギャラリー用 脳STL生成 (30%全脳・2色カット／汎用レール対応)"
  echo "  [b] Dockerコンテナを再ビルド (Dockerfile更新時)"
  echo "  [q] 終了"
  echo "============================================================"
  read -r -p "実行する番号を入力してください: " MENU_CHOICE

  rc=0
  case "$MENU_CHOICE" in
    1)
      set +e
      cmd_run_pipeline
      rc=$?
      set -e
      ;;
    2)
      set +e
      cmd_videos
      rc=$?
      set -e
      ;;
    3)
      set +e
      cmd_python_tool "render_longitudinal.py" 1
      rc=$?
      set -e
      ;;
    4)
      set +e
      cmd_python_tool "generate_stand.py" 0
      rc=$?
      set -e
      ;;
    5)
      set +e
      cmd_python_tool "generate_melonpan_case.py" 0
      rc=$?
      set -e
      ;;
    6)
      set +e
      cmd_python_tool "generate_nested_brain.py" 0
      rc=$?
      set -e
      ;;
    7)
      set +e
      cmd_python_tool "generate_monitor_brain.py" 0
      rc=$?
      set -e
      ;;
    b|B)
      set +e
      ensure_stl_image 1
      rc=$?
      set -e
      ;;
    q|Q)
      echo "終了します。"
      exit 0
      ;;
    *)
      echo "[案内] 1〜7、b、または q を入力してください。"
      continue
      ;;
  esac

  if [ "$rc" -ne 0 ]; then
    echo ""
    echo "[警告] 選択した処理がエラーで終了しました (終了コード: $rc)。"
  fi
  echo ""
  read -r -p "Enterキーでメニューに戻る（q で終了）: " NEXT_ACT
  if [[ "$NEXT_ACT" == "q" || "$NEXT_ACT" == "Q" ]]; then
    echo "終了します。"
    exit 0
  fi
done
