# buildMyGPT

![PyPI](https://img.shields.io/pypi/v/buildmygpt.svg)
[![PyPI Downloads](https://static.pepy.tech/badge/buildmygpt)](https://pepy.tech/projects/buildmygpt)
[![Tests](https://github.com/changyy/py-buildMyGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/changyy/py-buildMyGPT/actions/workflows/ci.yml)

Build your own small GPT: swap in your data, pretrain, fine-tune it for a task and measure it — on a Mac for quick
runs, on a Colab GPU (L4 / A100) for real ones, all from the terminal. The model and training loop follow
[nanoGPT](https://github.com/karpathy/nanoGPT); this project is not affiliated with it.

```bash
# your own text → your own xxxGPT (a folder of .txt / .md, or one file)
buildmygpt prepare text --input my_texts/ --out data/mytext
buildmygpt train text_char_mac data_dir=data/mytext out_dir=runs/mytext_mac
buildmygpt sample runs/mytext_mac --start "今天"
```

```bash
# or start from public data: 全唐詩 → a poem goes in, its title comes out; write poems from a title
buildmygpt init mineGPT && cd mineGPT
scripts/title_demo.sh
buildmygpt compose runs/tang_char_mac --title 夜雨思歸 --form 五言絕句
```

## What you can build

| You have | You get | Commands |
|---|---|---|
| a folder of text (.txt / .md) | a small GPT that writes in that style | `prepare text` → `train` → `sample` |
| input → output examples (JSONL) | a task model, e.g. article → title, measured against search baselines | `prepare pairs` → `train task=pairs` → `complete` / `evaluate` |
| nothing yet | from public 全唐詩 / 宋詩: poem → title, title → poem in a fixed form, modern Chinese → poem, 上聯 → 下聯 | `prepare poetry` / `couplets` → `compose` / `complete` |
| a question about how GPT works | every part built by hand and checked: autograd, attention, tokenizers, ablations | `micrograd` / `attention` / `tokenizers` |

Models are small (3M–95M parameters), trained from scratch on your own data for one task, on one machine: a
MacBook for minutes-long runs, a Colab GPU for longer ones. This is not a chat assistant, and it does not
fine-tune large pretrained models. See [Status and roadmap](#status-and-roadmap) for what is done and what is next.

## Features

- 📝 **Any text in** — `prepare text` turns a folder of .txt / .md (or one file) into a training corpus, split by document and fingerprinted; character level (Chinese, Japanese, small corpora) or GPT-2 BPE tokens like nanoGPT (`--tokenizer gpt2`, for English and large corpora)
- 🧪 **Learn by building** — micrograd, an annotated GPT, hand-written attention checked against PyTorch, ablation switches, tokenizer experiments
- 📚 **Public, reproducible data** — 全唐詩 and 宋詩 (Tang and Song poems, alone or together) at a pinned commit, with a sha256 fingerprint so everyone trains on byte-identical data
- 🎯 **Task models** — pretrain, then fine-tune on any input → output pairs from a JSONL file (poem → title, modern Chinese → poem, 上聯 → 下聯; multi-line outputs too), evaluated against simple baselines
- ✍️ **Compose** — generate candidate poems from a title or from a piece of modern Chinese and rank them like search results (form, imagery, originality, fluency)
- 🎛️ **Controlled generation** — force a poem's form while generating, discourage repeats, write the start of the output yourself (`--prefix`), reproducible sampling (`--seed`)
- ☁️ **Cloud GPU from the terminal** — Google's official Colab CLI: preflight check, automatic retry when no GPU is free, early stopping, guaranteed shutdown, compute units recorded
- 📦 **Export / import** — trained models as one `.tar.xz` with a sha256 manifest (30M parameters → 54 MB)
- 🤖 **Workspace + Claude Code skill** — `buildmygpt init` creates plan, journal, configs and scripts, and teaches an AI assistant the workflow

## Installation

```bash
pip install buildMyGPT        # or: uv tool install buildMyGPT
buildmygpt doctor             # python / torch / cuda | mps check
```

## Quick start

```bash
buildmygpt init mineGPT && cd mineGPT
scripts/quickstart.sh --quick     # the whole pipeline once: 16 s on a MacBook M1 Pro
scripts/title_demo.sh             # 全唐詩: prepare → pretrain → fine-tune poem → title → evaluate (~6 min on a MacBook M1 Pro)
```

`quickstart.sh` runs every stage once — `doctor`, micrograd and attention checks against PyTorch, tiny shakespeare, a
short training run — and files the log under `notes/` with a `JOURNAL.md` draft built from the real numbers.

## Mac or cloud GPU?

The same 唐詩GPT (30.05M parameters, 8 layers × 512 dims, 全唐詩, batch 64 × 256 characters, early stopping),
trained from scratch on three machines:

![Training time of the same Tang-poetry GPT on a MacBook M1 Pro, a Colab L4 and a Colab A100](https://raw.githubusercontent.com/changyy/py-buildMyGPT/main/docs/images/benchmark.png)

| | MacBook M1 Pro (32GB) | Colab L4 | Colab A100 (40GB) |
|---|---:|---:|---:|
| Precision | float32 (MPS) | bf16 + `torch.compile` | bf16 + `torch.compile` |
| Time per step | 1,146 ms | 133 ms | 27 ms |
| Throughput | ~14k tokens/s | ~123k tokens/s | ~607k tokens/s |
| **Training time** | **96.9 min** | **12.1 min** | **3.2 min** |
| **Best val loss** | **3.8572** | **3.8618** | **3.8527** |
| MFU | — | 17–22% | 29–39% |
| Cost | electricity | 0.33 compute units | 0.40 compute units |
| Waiting for a GPU (not billed) | — | 0–17 min | 19 min |

- **The cloud buys time, not quality.** All three reach the same val loss (within run-to-run noise) at step 2,500 and early-stop at 4,500.
- **The data is the ceiling.** 4.15M characters carry a 30M-parameter model for ~10 passes; after that it memorises. Without early stopping, the first L4 run took 24.9 min and 0.85 units for the same best model.
- **Train in the cloud, use on the Mac.** The model comes back as 70 MB of fp16 weights; sampling and `compose` run locally.
- **Availability is the hidden cost.** A100 requests returned "Service Unavailable" several times; `--retry-for` got one on the second round the next morning.

Full write-up (in Traditional Chinese): [同一個唐詩GPT，MacBook M1 Pro、Colab L4 與 A100 實測比較](https://blog.changyy.app/2026/11/tang-gpt-macbook-m1-pro-vs-colab-l4.html)

## Colab GPU from the terminal

Uses Google's official [Colab CLI](https://github.com/googlecolab/google-colab-cli) (macOS / Linux) and your own Colab compute units.

```bash
uv tool install google-colab-cli
colab usage                                          # one-time sign-in (paste the code from the browser)
buildmygpt colab check tang_char_a100                # preflight: CLI, sign-in + remaining units, data, package
buildmygpt colab run tang_char_a100                  # default GPU: L4 (cheaper, easier to get)
buildmygpt colab run tang_char_a100 --gpu A100,L4    # ask for an A100, fall back to L4
buildmygpt colab run tang_char_a100 --retry-for 2h   # no free GPU? keep trying every 5 min (waiting is free)
buildmygpt colab usage                               # remaining compute units
buildmygpt colab watch --until-idle                  # balance and running VMs every 5 min; warns about long-running VMs
```

`colab run` records your compute units, starts a GPU, runs a self-contained job on it (installs buildMyGPT, builds
public data on the VM, trains with early stopping), downloads the log, sample and model (fp16 weights + vocabulary) to
`runs/<run>/`, and always stops the VM — even on errors or Ctrl+C. The `*_a100` configs only set model size, bf16 and
`torch.compile`; they run on any recent CUDA GPU. `--wheel auto` ships this source checkout instead of the PyPI release,
`--upload-data` sends a small private dataset, `--dry-run` only writes the job.

## Use and keep your models

```bash
buildmygpt sample runs/tang_char_a100 --start $'春望\n'
buildmygpt compose runs/tang_char_a100 --title 夜雨思歸 --imagery 夜雨,孤燈,故園 --form 五言絕句 -n 40
buildmygpt export runs/tang_char_mac_full --pack     # → one .tar.xz: fp16 weights + vocabulary + log + sha256 manifest
buildmygpt import tang_char_mac_full.tar.xz          # → models/tang_char_mac_full/ (checksums verified)
```

Back up the exported model — it cannot be regenerated. The data does not need a backup: `buildmygpt prepare poetry`
rebuilds it in about a minute and checks the fingerprint (`--no-cache` deletes the downloaded JSON afterwards).

## Your own data

Any text works — notes, articles, a novel, lyrics, chat logs. Make an *xxx*GPT in three commands:

```bash
buildmygpt prepare text --input my_texts/ --out data/mytext      # a folder of .txt / .md (or one file)
buildmygpt train text_char_mac data_dir=data/mytext out_dir=runs/mytext_mac
buildmygpt sample runs/mytext_mac --start "今天"
```

- **Corpus** (`prepare text`): each file is a document (one file is split into paragraphs at blank lines); train / val
  are split by document with a hash, so the same document is never on both sides and a rebuild is identical.
  `.md` front matter, code blocks, images and HTML are stripped (`--raw` keeps them); `--min-freq N` turns rarer
  characters into `<unk>`; `stats.json` holds a sha256 fingerprint for `--expect`. Character-level by default, so
  Chinese, Japanese and English all work without a tokenizer download.
- **Tokenizer** (`--tokenizer gpt2`, also `cl100k_base` / `o200k_base`): tiktoken BPE as in nanoGPT — each file ends
  with `<|endoftext|>` (one file stays one document). English packs ~3.4 characters into a token, so the model sees
  more text per step; Chinese goes the other way — on 全唐詩 GPT-2 BPE averages 0.46 characters per token (≈2.2 tokens
  per character; `o200k_base` 0.90), so keep Chinese at character level. The vocabulary is fixed at
  50,257 tokens, which makes the embedding table the biggest part of a small model and needs more data. On tiny
  shakespeare (1.06M characters) with `text_char_mac` on a MacBook: char 1.78M parameters, val 1.372 nats per
  character in 2.6 min; GPT-2 BPE 11.4M parameters, val 1.325 nats per character (4.355 per token) in 12.3 min,
  best at step 1,000 before it memorises — samples are made of real words. `sample` / `complete` decode BPE the
  same way; `--form` / `compose --strict` need character level.
- **Model size**: `text_char_mac` is 4 layers × 192 (≈2–4M parameters depending on vocabulary) with early stopping —
  right for a few hundred thousand to a few million characters. `text_char_a100` (≈30M) needs millions of
  characters or it memorises. On Colab: `buildmygpt colab run text_char_a100 --upload-data`.
- **Task** (input → output, e.g. article → title): write `{"input": ..., "output": ...}` lines to a JSONL file,
  `buildmygpt prepare pairs` it with your corpus's `meta.pkl` (the default prompt's characters are already in a
  `prepare text` vocabulary; add others with `--extra-chars`; with a BPE vocabulary any prompt works), fine-tune with `task="pairs"` + `init_from="finetune"`,
  and check it with `buildmygpt evaluate`. Keep val examples out of the pretraining corpus. When an output spans
  several lines (a poem, a paragraph), add `--end $'\n\n'` so the newline inside it is not mistaken for the end, and
  give `complete` room with `--max-tokens`.
- Custom formats: any script that writes `train.bin` / `val.bin` / `meta.pkl` (format in the workspace's `scripts/README.md`).

## Example: modern Chinese → Tang poems

A model pretrained on 全唐詩 continues poems, but it has never seen 白話文 (modern Chinese) as input. Two ways to
turn 「好想家，窗外一直下雨，一個人點著燈睡不著」 into a 五言絕句:

**1. No training — `compose --text`.** The text is understood like a search query: modern words are mapped to
classical ones (想家 → 思歸 / 故園), imagery is picked, titles are found by BM25 over the corpus, then poems are
composed under each title and ranked together.

```bash
buildmygpt compose runs/tang_char_mac --text "好想家，窗外一直下雨，一個人點著燈睡不著" --form 五言絕句 -n 40 --strict
```

**2. Distillation — teach the model the task.** Pair real poems with 白話 versions of them (back-translation: the
real poem is the output, its modern rendering the input), then fine-tune on 白話 → poem. The 白話 can come from
people, from an existing parallel corpus whose license allows training, or from a model whose license explicitly
allows training other models on its outputs (e.g. an open-weight model). Many AI services forbid using their
outputs to train other models — read the terms first, and don't build a dataset by distilling a specific AI service.
One JSON line per poem; the output is the title and the poem:

```json
{"input": "古老的寺廟藏在柿子林裡，濃濃的樹蔭蓋住青灰色的屋瓦……", "output": "蒲中道中二首\n古剎棲杮林，綠陰覆蒼瓦。\n歲晏來品題，拾葉總堪寫。", "split": "train"}
```

```bash
buildmygpt prepare pairs --jsonl vernacular.jsonl --meta data/tang/meta.pkl --out data/tang_vern \
  --prompt $'\n詩：' --end $'\n\n'            # outputs span lines, so the end marker is a blank line
buildmygpt train tang_title_mac data_dir=data/tang_vern out_dir=runs/tang_vern_mac early_stop_patience=4
buildmygpt complete runs/tang_vern_mac --text "秋天的晚上，月亮很亮，想起遠方的媽媽" --max-tokens 80
```

Keep the val poems out of the pretraining corpus (split by poem id with the same hash as `prepare poetry`), or the
score only measures memory.

**Generate with control** (task model + `complete`):

```bash
# force the form while generating: always 5 characters, 「，」, 5 characters, 「。」 — the model still picks the words
buildmygpt complete runs/tang_vern_mac --text "颱風天停班停課，窗外風雨好大" --form 五言絕句 --rep-penalty 1.3 \
  --temperature 0.8 -n 5 --seed 1
# write the start of the output yourself, the model continues from it — e.g. choose the title
buildmygpt complete runs/tang_vern_mac --text "颱風天停班停課，窗外風雨好大" --form 五言絕句 --prefix $'嘲風\n'
```

If your outputs start with a plan line — e.g. 「意象：狂風、窗\n詩題\n詩」 — add `--header-lines 1` so `--form`
lets that line through; to choose the plan yourself, pass it as the prefix too:
`--header-lines 1 --prefix $'意象：狂風、窗、閉門\n'`. The prefix counts as part of the output, so `--form` continues
from wherever it ends (after a title, the model writes only the poem).

Measured on a 30M-parameter model fine-tuned on 1,704 distilled pairs, 30 modern inputs not like the training data
× 20 samples: `--form` took well-formed poems from 68% to 100%. Distillation beat `compose --text` on unseen poems
(character F1 against the real poem 0.240 vs 0.086; a random Tang poem scores 0.039). Modern ideas with no
classical counterpart (stock bonuses, smartphones) are still weak — a model this small needs far more pairs for them.

## Example: 對聯GPT (couplets)

The middle two couplets of every 律詩 (regulated verse) are parallel by rule, so 全唐詩 holds 43,281 public-domain
上聯 → 下聯 pairs:

```bash
buildmygpt prepare poetry && buildmygpt train tang_char_mac        # pretrain on 全唐詩 (skip if you have it)
buildmygpt prepare couplets                                        # → data/tang_couplet (val = poems never pretrained on)
buildmygpt train tang_couplet_mac                                  # fine-tune, ~1 minute on a MacBook
buildmygpt complete runs/tang_couplet_mac --text 海闊憑魚躍 --match-input --temperature 0.8 -n 5
buildmygpt complete runs/tang_couplet_mac --text 海闊憑魚躍 --pingze --temperature 0.8 -n 5   # also follow 平仄
buildmygpt pingze 海闊憑魚躍 天高任鳥飛                                # 仄仄平平仄 / 平平兩仄平, 3/3 positions OK
```

`--match-input` keeps the length and punctuation of the 上聯 and bans its characters. On the 2,248 val couplets the
model beats a search baseline that returns the 下聯 of the most similar training 上聯 (character F1 against the real
下聯 0.092 vs 0.065; random 0.011), and its lines are new: none copies a training 下聯. From the 30M model:
海闊憑魚躍 → 天高問鴈行 / 河長任鳥行; 明月照高樓 → 涼風吹廣陌.

`--pingze` adds the tonal rule of couplets from 平水韻 (the 1229 rhyme book, public domain; downloaded from Wikisource
at a pinned revision and checked by sha256): the 2nd, 4th and 6th character of each clause and its last character take
the opposite tone of the 上聯, and the 下聯 ends on a level (平) tone. Old 入聲 characters such as 國, 白, 石 count as
仄, which modern Mandarin tones get wrong. Real 唐詩 couplets meet 92.8% of these positions, a random 下聯 67.6%;
the fine-tuned models already reach 95–96% on their own, and `--pingze` makes it 100% with the same character F1.

## Workspace layout (`buildmygpt init`)

```text
mineGPT/
├── PLAN.md / JOURNAL.md / CLAUDE.md
├── .claude/skills/build-my-gpt/SKILL.md   # Claude Code skill
├── configs/                                # copies of the builtin configs, edit freely
├── colab/train_on_a100.ipynb               # browser alternative to `colab run`
├── notes/                                  # per-stage notes and small results
├── data/  runs/                            # git-ignored
└── scripts/                                # quickstart.sh, title_demo.sh, keep_run.sh, a100_roundtrip.sh + your own
```

## Commands

| command | what it does |
|---|---|
| `init [dir] [--name]` | create a workspace |
| `skill install [--user]` | install the Claude Code skill into `./.claude/skills` or `~/.claude/skills` |
| `eject [workspace]` | copy the whole package into `lab/buildmygpt`; `python -m buildmygpt ...` run from `lab/` uses that copy |
| `where` | print the package source path (read `nanogpt/model.py`) |
| `micrograd gradcheck\|moons` | autograd experiments |
| `attention check` | hand-written attention vs `scaled_dot_product_attention` and the model, causal-mask leak test |
| `attention show <run> --text T` | top attended positions per token (`--layer`, `--head`, `--topk`) |
| `prepare text --input F\|DIR --out D` | your .txt / .md files → `train.bin` / `val.bin` / `meta.pkl`, split by document; char-level (`--min-freq`, `--extra-chars`) or `--tokenizer gpt2` BPE; `--raw`, `--expect` |
| `prepare shakespeare` | download tiny shakespeare → `train.bin` / `val.bin` / `meta.pkl` |
| `prepare poetry [--collection tang\|song\|tang+song] [--author 蘇軾]` | chinese-poetry (pinned commit) → LM corpus + content → title pairs; `tang+song` merges both (304,685 poems → `data/tang_song`), each poem keeping its own train/val split; `--no-cache`, `--expect` |
| `prepare couplets [--collection tang\|song\|tang+song]` | 對聯 pairs from regulated verse (律詩 couplets 2 and 3 are parallel by rule): 上聯 → 下聯, split like `prepare poetry`; needs `prepare poetry` first |
| `prepare pairs --jsonl F --meta M --out D` | your `{"input","output"}` JSONL → pairs reusing an existing vocabulary; `--prompt`, `--end` (`$'\n\n'` for multi-line outputs) |
| `tokenizers <corpus.txt>` | char unigram/bigram vs GPT-2 / cl100k / o200k BPE |
| `train <config> [k=v ...]` | train; `--help-keys` lists keys and builtin configs; ablations `use_pos_emb=False`, `causal=False`; fine-tune `task=pairs init_from=finetune init_ckpt=...`; `early_stop_patience` |
| `sample <run> [--seed N]` | generate text from a checkpoint; the same seed gives the same text (default 42) |
| `compose <run> --title T [--imagery a,b] [--form 五言絕句] [-n 20]` | poems from a title, ranked by form / imagery / originality / fluency |
| `compose <run> --text "白話文" [--form 五言絕句] [-n 40] [--strict]` | modern Chinese → poems: expand words to classical ones, pick imagery, find titles by BM25, compose under each, rank together |
| `complete <run> --text T` | task model: input → output (e.g. poem → title); `--temperature 0.8 -n 5 --seed N` to sample; `--form 五言絕句 [--rep-penalty 1.3] [--header-lines 1]` forces a poem's form while generating (header lines = a free plan line before the title); `--prefix T` writes the start of the output for the model; `--match-input` (couplets) keeps the input's length and punctuation and reuses none of its characters; `--pingze` also follows the couplet's 平仄 |
| `pingze 上聯 [下聯]` | 平仄 of each character from 平水韻 (平 / 仄 / 兩 for either); with two lines, which positions follow the couplet rule |
| `evaluate <run> [-n 300]` | task model on val pairs vs TF-IDF keywords and the most common title |
| `export <run> [--pack\|--zip]` | fp16 weights + vocabulary + log in one folder; `--pack` `.tar.xz` / `--zip` with a sha256 manifest |
| `import <archive>` | unpack an exported model into `models/<name>/` and verify every sha256 |
| `summary <run>` | `JOURNAL.md` entry draft from `log.jsonl` |
| `colab check\|run <config> [k=v ...]` | Colab GPU from the terminal: preflight / run (`--gpu`, `--retry-for`, `--wheel auto`, `--upload-data`, `--dry-run`) |
| `colab usage` / `colab watch` | remaining compute units / periodic balance and running-VM check |
| `colab notebook [-o path]` | (re)generate the browser notebook (not yet run on a real Colab; `colab run` is the tested path) |
| `drive push <dataset>` / `drive pull <run>` | Google Drive sync via rclone (not yet run against a real Drive) |

## Status and roadmap

buildMyGPT grew in four steps, all usable today:

1. **Learn nanoGPT by rebuilding it** — micrograd, hand-written attention checked against PyTorch, ablations
   (no causal mask, no position embedding), char vs BPE tokenizers.
2. **Cloud GPU from the terminal** — `colab run` gets an L4 or A100 through Google's Colab CLI, builds the data on
   the VM, trains with early stopping, downloads the model and stops the VM. The same 唐詩GPT took 96.9 min on a
   MacBook M1 Pro, 12.1 min on an L4 and 3.2 min on an A100.
3. **唐詩GPT as the worked example** — reproducible public data (fingerprinted), pretraining, then task models:
   poem → title, title → poem with a forced form, modern Chinese → poem, 對聯GPT. Pretraining on 全唐詩 + 宋詩
   instead of 全唐詩 alone lowered the 全唐詩 val loss from 3.81 to 3.45 nats per character with the same 30M model;
   a 95M model on the same data overfit sooner (3.50).
4. **Your own data** — `prepare text` (character level or GPT-2 BPE) and `prepare pairs` (any input → output JSONL),
   with the same training, constrained generation and evaluation.

Next, roughly in this order (plans, not promises):

- task models fine-tuned from the 唐 + 宋 base: does better pretraining give better titles and couplets?
- a browser demo: export a trained model as one web page that runs it locally, so others can try it without installing anything
- a non-poetry walkthrough on public data, end to end with `prepare text` / `prepare pairs`
- the remaining nanoGPT features: start from GPT-2 weights (`init_from=gpt2`), streaming `prepare text` for large corpora, multi-GPU

## Credits

Model and training loop follow Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and
[micrograd](https://github.com/karpathy/micrograd) (MIT), rewritten with explanatory comments.
全唐詩 and 宋詩 come from [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT), downloaded at run time.
平仄 come from 平水韻 (public domain) as transcribed on [Wikisource](https://zh.wikisource.org/wiki/平水韻), downloaded at run time.

## License

MIT — see `LICENSE`, which also carries the MIT notices of nanoGPT and micrograd.
