# Changelog

## 1.20261130.1010600

- `prepare text --input <file|dir> --out data/<name>`: turn your own .txt / .md files into a char-level corpus — any
  text becomes an *xxx*GPT. Train / val are split by document (one file: by blank-line paragraph) with a hash, so the
  same document is never on both sides; .md front matter, code blocks, images and HTML are stripped (`--raw` keeps
  them); `--min-freq` → `<unk>`; the vocabulary already holds the `prepare pairs` default prompt (`--extra-chars`
  for more); `stats.json` with a sha256 fingerprint and `--expect`.
- Builtin configs `text_char_mac` (4 × 192, early stopping) and `text_char_a100` (≈30M) with `data_dir=data/text`.
- Checked on a MacBook M1 Pro: tiny shakespeare as one input file → 7,222 paragraphs, 1.06M training characters;
  `text_char_mac` 500 steps, val loss 4.25 → 2.07 in 0.6 min.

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
