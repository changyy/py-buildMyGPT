#!/usr/bin/env bash
# 「給內容、寫標題」任務的完整示範，用公開的全唐詩，任何人都能重現：
#   準備資料 → 預訓練（學唐詩）→ 任務微調（內文 → 詩題）→ 跟 TF-IDF 抽關鍵字比 → 收進 notes/06_title_task/
#   scripts/title_demo.sh            # Mac 設定（MacBook M1 實測約 6 分鐘，含第一次下載）
#   scripts/title_demo.sh --quick    # 少量步數，只確認管線會動（約 2 分鐘，分數沒有意義）
# 換成自己的資料：把「內文 → 標題」寫成 JSONL，見 scripts/README.md
set -euo pipefail
cd "$(dirname "$0")/.."
PRE=tang_char_mac; FT=tang_title_mac; P_EXTRA=(); F_EXTRA=()
if [ "${1:-}" = "--quick" ]; then
  PRE=tang_char_quick; FT=tang_title_quick
  P_EXTRA=(out_dir=runs/$PRE max_iters=300 lr_decay_iters=300 eval_interval=100 eval_iters=20)
  F_EXTRA=(out_dir=runs/$FT init_ckpt=runs/$PRE/ckpt.pt max_iters=100 lr_decay_iters=100 eval_interval=50 eval_iters=20)
fi
step() { printf '\n== %s\n' "$*"; }

step "1/5 data: 全唐詩 (chinese-poetry, pinned commit)"
[ -f data/tang/pairs_train.bin ] && echo "data/tang exists" || buildmygpt prepare poetry
step "2/5 pretrain: language model on poems";   buildmygpt train tang_char_mac ${P_EXTRA[@]+"${P_EXTRA[@]}"}
step "3/5 fine-tune: poem → title";              buildmygpt train tang_title_mac ${F_EXTRA[@]+"${F_EXTRA[@]}"}
step "4/5 evaluate vs TF-IDF keywords";          buildmygpt evaluate "runs/$FT" -n 300
step "5/5 record"
scripts/keep_run.sh "$PRE" 06_title_task
scripts/keep_run.sh "$FT" 06_title_task
cp "runs/$FT/eval_val.json" "notes/06_title_task/$FT/"
echo
echo "try it:  buildmygpt complete runs/$FT --text \"國破山河在，城春草木深。\""
