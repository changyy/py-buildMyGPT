# 02_nanogpt_core

One question per piece: write it by hand → check against PyTorch → ablate it in a full run.

- `buildmygpt attention check > attention_check.txt`
- `buildmygpt train <config> out_dir=runs/ablation_<name> use_pos_emb=False` (or `causal=False`), keep `log.jsonl` + `sample.txt` here
- `buildmygpt attention show runs/<run> --text "..." > attention_show.txt`
