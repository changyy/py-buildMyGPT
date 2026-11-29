# Changelog

## 1.20261129.1151348

- `sample --seed N`: choose the random seed (default 42, as before). The same seed gives the same text; change it to see
  other samples from the same model.

## 1.20261129.1105647

First version.

- `init`: workspace scaffold (PLAN / JOURNAL / CLAUDE.md, configs, scripts, browser Colab notebook) with a bundled
  Claude Code skill; scripts `quickstart.sh`, `title_demo.sh`, `keep_run.sh`, `a100_roundtrip.sh`.
- Learning tools: micrograd with gradcheck, an annotated GPT with ablation switches (`use_pos_emb`, `causal`),
  `attention check` / `attention show`, `tokenizers` (char N-gram vs BPE), `eject`.
- Data: tiny shakespeare; `prepare poetry` (chinese-poetry 全唐詩 / 宋詩 at a pinned commit, optional author filter)
  with sha256 fingerprints, a shipped reference, `--expect` and `--no-cache`; `prepare pairs` for your own JSONL.
- Training: one script for cpu / mps / cuda (bf16, TF32, `torch.compile`), `time_budget_min`, early stopping, atomic
  checkpoints, resume, `log.jsonl`, MFU against the assigned GPU's peak; task fine-tuning (`task="pairs"`,
  `init_from="finetune"`); the final sample comes from the best checkpoint.
- Use and measure: `sample`, `complete`, `compose` (poems from a title, ranked by form / imagery / originality /
  fluency), `evaluate` (vs TF-IDF keywords and the most common title), `summary` (JOURNAL draft).
- Models: `export` (fp16 weights + vocabulary + log; `--pack` .tar.xz / `--zip` with a sha256 manifest) and `import`.
- Colab GPU from the terminal via the official Colab CLI: `colab check` / `run` / `usage` / `watch` — preflight,
  GPU fallback list, `--retry-for`, self-contained jobs (`--wheel auto`, `--upload-data`), model download,
  guaranteed shutdown, compute units recorded. Verified on a MacBook M1 Pro, a Colab L4 and a Colab A100.
