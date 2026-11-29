#!/usr/bin/env bash
# 把一次訓練的 log.jsonl / sample.txt 收進 notes/，並產生可貼進 JOURNAL.md 的草稿（數字全部來自 log）
#   scripts/keep_run.sh <run> [notes_subdir]      # runs/<run> → notes/<notes_subdir>/<run>（預設 notes/runs）
set -euo pipefail
cd "$(dirname "$0")/.."
run="${1:?usage: scripts/keep_run.sh <run> [notes_subdir]}"
dst="notes/${2:-runs}/$run"
[ -f "runs/$run/log.jsonl" ] || { echo "runs/$run/log.jsonl not found"; exit 1; }
mkdir -p "$dst"
cp "runs/$run/log.jsonl" "$dst/"
if [ -f "runs/$run/sample.txt" ]; then cp "runs/$run/sample.txt" "$dst/"; fi
buildmygpt summary "runs/$run" | tee "$dst/summary.md"
echo
echo "saved to $dst/ — paste the entry above into JOURNAL.md, fill in machine and takeaway"
