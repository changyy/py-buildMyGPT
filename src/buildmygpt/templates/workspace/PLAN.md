# {{name}} — study plan

Created {{date}} with buildMyGPT {{version}}.

## Goals
- Understand a GPT end to end by building it: autograd → transformer → data → training at scale.
- Train a small (10M–50M params) model on my own corpus on a Colab A100 and compare it with a Mac baseline.
- Write up each stage (blog posts / notes) using only measured numbers.

## Stages

Start with `scripts/quickstart.sh --quick`: it touches stages 01–04 once in about a minute.

- [ ] 01 micrograd: gradcheck vs PyTorch, train the two-moons MLP
- [ ] 02 nanoGPT core: read `nanogpt/model.py`; `buildmygpt attention check`; ablate position embedding / causal mask and compare val loss
- [ ] 03 data: prepare corpus, compare N-gram vs BPE tokenizers
- [ ] 04 Mac smoke runs: shakespeare_char_mac, then your own corpus
- [ ] 05 A100: `colab/train_on_a100.ipynb` with default params (shakespeare_char_a100 baseline: throughput / MFU), then your own corpus
- [ ] 06 a task model: `scripts/title_demo.sh` (全唐詩 poem → title vs TF-IDF), then your own input → output pairs
- [ ] 07 write-ups

## Compute budget
Track Colab compute units used per run in JOURNAL.md.
