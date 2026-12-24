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

if [ ! -f "./render_longitudinal.py" ]; then
  echo "[エラー] render_longitudinal.py が見つかりません。"
  exit 1
fi

if ! docker image inspect "$STL_IMAGE" >/dev/null 2>&1; then
  echo "=== 初回コンテナをビルド中 ==="
  docker build --platform linux/amd64 -t "$STL_IMAGE" .
fi

mkdir -p fastsurfer_out output

TTY_FLAGS="-i"
if [ -t 0 ]; then
  TTY_FLAGS="-it"
fi

if [ "$#" -gt 0 ]; then
  docker run --rm --platform linux/amd64 $TTY_FLAGS \
    -u "$(id -u):$(id -g)" \
    -v "$PWD/render_longitudinal.py:/app/render_longitudinal.py:ro" \
    -v "$PWD/fastsurfer_out:/fs_out:ro" \
    -v "$PWD/output:/stl_out" \
    "$STL_IMAGE" \
    /app/render_longitudinal.py "$@"
else
  docker run --rm --platform linux/amd64 $TTY_FLAGS \
    -u "$(id -u):$(id -g)" \
    -v "$PWD/render_longitudinal.py:/app/render_longitudinal.py:ro" \
    -v "$PWD/fastsurfer_out:/fs_out:ro" \
    -v "$PWD/output:/stl_out" \
    "$STL_IMAGE" \
    /app/render_longitudinal.py --interactive
fi

echo ""
if [ -t 0 ]; then
  read -r -p "Enterキーで閉じます..."
fi