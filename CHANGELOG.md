# Changelog

## 1.20261201.1204202

- `complete --pingze` (implies `--match-input`): couplets also follow 平仄. The tones come from 平水韻 (1229, public
  domain), downloaded from Wikisource at a pinned revision and checked by sha256: 8,550 characters (平 3,120 / 仄 4,558 /
  both 872), covering 97.9% of the characters in the 全唐詩 couplets; old 入聲 characters (國、白、石) count as 仄.
  Rule: the 2nd / 4th / 6th character of each clause and its last character take the opposite tone of the 上聯, and the
  下聯 ends on 平. `constrained.generate(allow={position: characters})` restricts any position to a set of characters.
- `buildmygpt pingze 上聯 [下聯]` prints each character's tone and, for a couplet, which positions follow the rule.
- Measured on the 2,248 val couplets: real 下聯 meet 92.8% of the rule's positions, a random 下聯 67.6%, BM25 retrieval
  74.3%; `tang_couplet_mac` 95.8% with `--match-input`, 100% with `--pingze` (character F1 0.0922 → 0.0923).

## 1.20261201.1091144

- `prepare poetry --collection tang+song` (also for `prepare couplets`): one corpus from 全唐詩 and 宋詩 —
  304,685 poems, 21.8M training characters, vocabulary 12,901 → `data/tang_song`. Every poem keeps the train/val
  split it has in its own collection, so the 全唐詩 val poems stay unseen and models trained on either corpus can be
  compared on them. The full 全唐詩 fingerprint is unchanged. `colab run` builds `data/tang_song` (and `data/song`)
  on the VM.
- Measured (Colab, same 30M model as `tang_char_a100`): 全唐詩 val loss 3.81 → 3.45 nats per character
  (perplexity 45 → 32) when trained on 唐+宋 instead of 唐 alone. A 95M model on the same data overfit sooner and
  scored 3.50.
- `colab run`: the Colab session name now includes the run name and a random suffix. Two runs started in the same
  second used to get the same session name, so they could share one VM and the first `colab stop` ended both.

## 1.20261130.1210601

- 對聯GPT: `prepare couplets` builds 上聯 → 下聯 pairs from regulated verse — couplets 2 and 3 of a 律詩 must be
  parallel (對仗) by rule. 全唐詩: 43,281 couplets (41,033 train / 2,248 val), split by poem with the same hash as
  `prepare poetry`, so val couplets come from poems the pretrained model never saw. Public-domain text via
  chinese-poetry (MIT). Builtin config `tang_couplet_mac` fine-tunes `tang_char_mac` (about 1 minute on a MacBook).
- `complete --match-input`: the output keeps the input's length and punctuation and reuses none of its characters
  (98.8% of real couplets share no character between the lines); `constrained.generate(pattern=, avoid=)`.
- `prepare poetry` always keeps 「下聯」 in the vocabulary (the full 全唐詩 vocabulary and fingerprint are unchanged).
- Measured on the 2,248 val couplets (greedy): character F1 against the real 下聯 — random 0.011, BM25 retrieval of the
  most similar train 上聯 0.065, `tang_couplet_mac` 0.088, with `--match-input` 0.092; well-formed 0.675 → 0.999.

## 1.20261130.1201243

- `prepare text --tokenizer gpt2` (also `cl100k_base`, `o200k_base`): tiktoken BPE tokens as in nanoGPT, instead of
  characters. Each file is one document ending with `<|endoftext|>`; a single file stays one document (paragraphs
  joined by blank lines). `stats.json` adds `tokens_train` / `tokens_val` / `chars_per_token`; the fingerprint
  (`--expect`) works the same. Training, `sample` and `complete` already decoded BPE vocabularies.
- `prepare pairs` accepts a BPE `meta.pkl` too, so task fine-tuning works on top of a BPE-pretrained model.
- `complete --form` stops with a clear message on a BPE vocabulary (forms are counted in characters).
- Tiny shakespeare on a MacBook with `text_char_mac`: char 1.78M parameters, val 1.372 nats / character in 2.6 min;
  GPT-2 BPE 11.4M parameters, 1.325 nats / character (4.355 / token) in 12.3 min, best at step 1,000.

## 1.20261130.1133232

- Constrained decoding can start with free "header" lines before the title: `complete --form 五言絕句 --header-lines 1`
  (`constrained.generate(..., header=1)`). For task models trained to write a plan line first — e.g.
  「意象：月、故鄉」, then the title and the poem — the plan line is free text (up to 40 characters, no `<unk>`) and
  the poem after it still keeps the exact form.
- `complete --prefix TEXT` (`tasks.complete(..., prefix=)`): write the start of the output for the model and let it
  continue — e.g. `--prefix $'嘲風\n'` to choose the title, `--prefix 意象：` so a plan line always starts the right
  way, or `--header-lines 1 --prefix $'意象：狂風、風雨\n'` to choose the imagery yourself. With `--form` the prefix
  counts as part of the output, and the form continues from where it ends.

## 1.20261130.1094422

- Constrained decoding for poems: `complete --form 五言絕句` (and 七言絕句 / 五言律詩 / 七言律詩) and `compose --strict`
  force the form while generating — a title of Chinese characters, then exactly 5 (or 7) characters, 「，」, 5 (or 7),
  「。？！」 per couplet. Malformed lines can no longer appear; the model still decides the words. `--rep-penalty`
  (e.g. 1.3) discourages characters already used in the poem, and three identical characters in a row are banned.
- `complete --seed N`: reproducible sampling with `--temperature > 0`.
- `import` / `export` suggest `complete` for task models (decided by the logged `task`, not by the vocabulary) and
  `sample` / `compose` for language models.

## 1.20261130.1085801

- Multi-line task outputs: `prepare pairs --end` sets the end-of-output marker (default newline). Use `$'\n\n'` when
  outputs contain newlines — e.g. 白話 → a poem with its title. `prepare pairs` now refuses outputs that contain the
  end marker instead of building a dataset that stops early.
- `complete --max-tokens N` (default 48) for longer outputs; generation stops as soon as a multi-character end marker
  appears (`GPT.generate(stop_seq=...)`), not only single-token ones.
- Checked with a 白話 → 詩 model distilled on 1,704 pairs: the CLI rebuild (`prepare pairs --prompt $'\n詩：' --end
  $'\n\n'`) is byte-identical to the experiment's data, and `complete` returns the title and both lines of the poem.

## 1.20261130.1071549

- `compose --text "白話文"` (or `--text-file`): a modern-Chinese passage → poems, with no extra training. The passage is
  treated as a search query: modern words are expanded to classical ones (想家 → 思歸、故園; 下雨 → 夜雨), one image per
  source word becomes the imagery, 全唐詩 titles are retrieved by BM25, and a new scene + feeling title is built
  (夜雨 + 思歸 → 夜雨思歸); candidates under every title are ranked together. `--titles N`; `--title` / `--imagery`
  still override. Prints the query understanding so each step can be checked.
- Checked on a MacBook M1 Pro (CPU, the 30M L4 model): 42 candidates in 4.6–8.0 s; form 1.00 on every top poem, imagery
  hits 0.00–0.50 — the meaning still drifts, which is what a fine-tuned 白話 → poem model has to beat.

(The `prepare text` entry below was never released on its own; it ships in this version.)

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
