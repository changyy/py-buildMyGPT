#!/usr/bin/env bash
# 本機一鍵跑完整條管線：環境檢查 → micrograd / attention 跟 PyTorch 對答案 → 準備 tiny shakespeare → 訓練 → 生成 → 記錄
#   scripts/quickstart.sh            # Mac 設定（Apple Silicon 訓練約 1–2 分鐘）
#   scripts/quickstart.sh --quick    # 只跑 200 iters，先確認管線會動（沒有 GPU 也很快）
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=quickstart
EXTRA=()
if [ "${1:-}" = "--quick" ]; then
  RUN=quickstart_quick
  EXTRA=(max_iters=200 lr_decay_iters=200 eval_interval=100 eval_iters=20)
fi
step() { printf '\n== %s\n' "$*"; }

step "1/6 environment";           buildmygpt doctor
step "2/6 micrograd vs PyTorch";  buildmygpt micrograd gradcheck
step "3/6 attention vs PyTorch";  buildmygpt attention check
step "4/6 data";                  [ -f data/shakespeare_char/train.bin ] && echo "data/shakespeare_char exists" || buildmygpt prepare shakespeare
step "5/6 train";                 buildmygpt train shakespeare_char_mac out_dir="runs/$RUN" ${EXTRA[@]+"${EXTRA[@]}"}
step "6/6 record";                scripts/keep_run.sh "$RUN" 04_mac_runs

cat <<NEXT

next:
  buildmygpt sample runs/$RUN --start "ROMEO:"   # generate more text from the checkpoint
  colab/train_on_a100.ipynb                        # same pipeline on a Colab A100 (default params work as-is)
  scripts/a100_roundtrip.sh pull shakespeare_char_a100   # afterwards: bring the A100 run back into notes/
NEXT
