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

STL_IMAGE="brain-stl-builder:latest"

if ! docker info >/dev/null 2>&1; then
  echo "[エラー] Docker Desktop が起動していません。起動してから再実行してください。"
  exit 1
fi

if [ ! -f "./render_videos.py" ]; then
  echo "[エラー] render_videos.py が見つかりません。"
  exit 1
fi

# イメージ未作成時のみビルド（普段は0秒スキップ）
if ! docker image inspect "$STL_IMAGE" >/dev/null 2>&1; then
  echo "=== 初回コンテナをビルド中 ==="
  docker build --platform linux/amd64 -t "$STL_IMAGE" .
fi

shopt -s nullglob
CASES=()
for d in output/*/; do
  d="${d%/}"
  sid="$(basename "$d")"
  [[ "$sid" == .* ]] && continue
  [[ "$sid" == .* || "$sid" == "longitudinal" ]] && continue
  CASES+=("$sid")
done

if [ "${#CASES[@]}" -eq 0 ]; then
  echo "[案内] output/ 内に生成済みの症例フォルダがありません。"
  echo "先に run_mac.command を実行してSTLを生成してください。"
  read -r -p "Enterキーで閉じます..."
  exit 0
fi

echo "============================================================"
echo " 対象症例を選んでください"
echo "============================================================"
i=1
for c in "${CASES[@]}"; do
  echo "  [$i] $c"
  i=$((i + 1))
done
echo ""
read -r -p "症例番号を入力 (Enterで [1]): " CASE_IDX
CASE_IDX="${CASE_IDX:-1}"
if ! [[ "$CASE_IDX" =~ ^[0-9]+$ ]] || [ "$CASE_IDX" -lt 1 ] || [ "$CASE_IDX" -gt "${#CASES[@]}" ]; then
  echo "[エラー] 無効な番号です。"
  exit 1
fi
TARGET_CASE="${CASES[$((CASE_IDX - 1))]}"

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
read -r -p "番号を入力 (例: 1 3 4 / Enterで 1 3 4): " CHOICE
CHOICE="${CHOICE:-1 3 4}"

PRESETS=()
HAS_CUT=0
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
  exit 1
fi

EXTRA_ARGS=()
if [ "$HAS_CUT" -eq 1 ]; then
  echo ""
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
  -v "$PWD/render_videos.py:/app/render_videos.py:ro" \
  -v "$PWD/output:/stl_out" \
  "$STL_IMAGE" \
  /app/render_videos.py \
  --case_dir "/stl_out/$TARGET_CASE" \
  --presets "${PRESETS[@]}" \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

echo ""
echo "完了しました！ output/${TARGET_CASE}/videos/ を確認してください。"
if [ -t 0 ]; then
  read -r -p "Enterキーで閉じます..."
fi