#!/usr/bin/env bash
# A100 前後的本機動作（需要 rclone 與名為 gdrive 的 Google Drive remote；可用 BUILDMYGPT_RCLONE_REMOTE 改名）
#   scripts/a100_roundtrip.sh push [dataset]       # data/<dataset> → Drive（預設 shakespeare_char；Colab 也能自己準備它）
#   scripts/a100_roundtrip.sh pull <run> [--ckpt]  # Drive runs/<run> → runs/<run>，再收進 notes/05_a100/
# 沒裝 rclone：從 Drive 網頁下載 buildMyGPT/runs/<run>/ 到 runs/<run>/，再執行 scripts/keep_run.sh <run> 05_a100
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  push) buildmygpt drive push "${2:-shakespeare_char}" ;;
  pull) run="${2:?usage: scripts/a100_roundtrip.sh pull <run> [--ckpt]}"; shift 2
        buildmygpt drive pull "$run" "$@"
        scripts/keep_run.sh "$run" 05_a100 ;;
  *) echo "usage: scripts/a100_roundtrip.sh push [dataset] | pull <run> [--ckpt]"; exit 1 ;;
esac
