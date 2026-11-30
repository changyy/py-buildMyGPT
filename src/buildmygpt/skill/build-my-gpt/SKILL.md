---
name: build-my-gpt
description: Guide a buildMyGPT workspace — building a small GPT from your own data (data → pretrain → task fine-tune → evaluate) and learning how it works on the way (micrograd, attention, tokenizers), with the `buildmygpt` CLI. Use when working in a workspace created by `buildmygpt init`, when asked to prepare data, run or plan an experiment (Mac or Colab A100), fine-tune or evaluate a task model, or write up results in JOURNAL.md.
---

# buildMyGPT research workspace

This workspace builds a small GPT for a concrete task from its owner's data, and learns how it works on the way. When explaining, analogies from systems and search engines work well (attention ≈ soft retrieval over the context, tokenizer ≈ index-time term segmentation, embedding table ≈ dictionary).

## Layout (created by `buildmygpt init`)

| Path | Purpose |
|---|---|
| `PLAN.md` | goals and stages — read first; update when the plan changes |
| `JOURNAL.md` | dated research log: what was run, exact numbers, what was learned |
| `configs/` | training configs (Python assignments; keys = `buildmygpt train --help-keys`) |
| `notes/0X_*/` | per-stage notes and small result files (txt/json/png) |
| `data/` | prepared corpora (`train.bin`, `val.bin`, `meta.pkl`) — git-ignored, synced via Google Drive |
| `runs/` | local training outputs — git-ignored |
| `scripts/` | `quickstart.sh`, `keep_run.sh` (run → notes + JOURNAL draft), `a100_roundtrip.sh`, plus workspace-specific helpers |
| `colab/train_on_a100.ipynb` | Colab runner notebook (regenerate with `buildmygpt colab notebook`) |

## Stages

First contact with a new workspace: `scripts/quickstart.sh --quick` (about a minute) proves the whole local pipeline works; the Colab notebook with default parameters does the same on an A100.


1. **micrograd** — `buildmygpt micrograd gradcheck` / `buildmygpt micrograd moons`. Goal: understand the computation graph, topological backward, and how chain rule flows back through a DAG.
2. **nanoGPT core** — read `buildmygpt where` source (`nanogpt/model.py` is annotated). `buildmygpt eject` copies the source into `lab/` to modify it. Take it apart one question at a time: write the piece by hand, check it against PyTorch (`buildmygpt attention check`), then ablate it in a full run (`use_pos_emb=False`, `causal=False`) and record the val loss change. `buildmygpt attention show <run> --text ...` prints what each position attends to.
3. **data & tokenizers** — `buildmygpt prepare shakespeare`; your own corpus: `buildmygpt prepare text --input <file|dir> --out data/<name>` (add `--tokenizer gpt2` for English or large corpora: BPE tokens like nanoGPT, bigger embedding, needs more data) then `buildmygpt train text_char_mac data_dir=data/<name>` (a script in `scripts/` writing the format in `scripts/README.md` only for custom parsing); `buildmygpt tokenizers <corpus.txt>` compares tokenizers.
4. **Mac smoke run** — `buildmygpt train shakespeare_char_mac` (minutes on Apple Silicon MPS). Always smoke-test a config locally (small `max_iters`) before spending A100 time.
5. **A100 pretraining** — Colab notebook; see workflow below.
6. **A task model** — pretrain (`task="lm"`), then fine-tune on input → output pairs (`task="pairs"`, `init_from="finetune"`, `init_ckpt=...`; loss only on the output). Public demo: `scripts/title_demo.sh` (全唐詩, poem → title, `buildmygpt prepare poetry`; `--author 蘇軾 --collection song` for one poet). Own data: JSONL → `buildmygpt prepare pairs` reusing the corpus `meta.pkl`. Always report `buildmygpt evaluate` against the TF-IDF and most-common-title baselines, and keep val examples out of the pretraining corpus.

## Control plane vs compute plane

- **Mac (control plane)**: write code/configs, prepare data, smoke-test, commit, analyse results.
- **Colab A100 (compute plane)**: only for real training. Data goes up via Google Drive (`buildmygpt drive push <name>`, needs an rclone Drive remote, or manual upload to `MyDrive/buildMyGPT/data/<name>/`). The notebook trains with `out_dir` on Drive, then releases the runtime.
- Results come back via Drive (`buildmygpt drive pull <run>`) or the notebook's `PUSH_RESULTS` (commits `log.jsonl` / `sample.txt` to `notes/runs/<run>/`). If the workspace lives in a subfolder of a bigger repo, set `WORKSPACE_SUBDIR`.
- Protect compute units: set `time_budget_min` in A100 configs, `init_from = "resume"` for reconnects, keep `AUTO_RELEASE = True`.

## Colab GPU from the terminal

Prefer the terminal path over the browser notebook: `buildmygpt colab check <config>` first (it lists anything missing with the fix — Colab CLI, one-time `colab usage` sign-in, data, package), then `buildmygpt colab run <config>` (default GPU L4 — cheaper and easier to get; `--gpu A100,L4` to try an A100 first). Starting a GPU spends the owner's compute units: confirm with the user before `colab run`, report `buildmygpt colab usage` before and after, and use a short smoke run (e.g. `max_iters=200`) before a long one. Record the units used from `runs/<run>/colab_record.json` in `JOURNAL.md`. While a long run is going, `buildmygpt colab watch --until-idle` (or a periodic `colab usage` + `colab sessions`) is the safety net against a VM left running; the balance lags a few minutes.

## Rules

- Never invent numbers. Every loss, speed or MFU figure in notes or posts must come from a real run's output or `log.jsonl`. If something has not been run yet, say so.
- After each experiment run `scripts/keep_run.sh <run> [notes_subdir]` (or `buildmygpt summary runs/<run>`) and append the draft to `JOURNAL.md`. The draft already has date, device, model config, best / final val loss, wall time, tok/s, MFU (CUDA) and a sample excerpt, all from `log.jsonl`; fill in the machine (Mac model / GPU), the command if it is not obvious, and a one-line takeaway.
- Keep secrets out of git: GitHub tokens live in Colab Secrets only; `.env` is ignored.
- Data in git: keep only small computed pieces (`data/*/stats.json` with its fingerprint, `data/*/meta.pkl`). Raw sources are downloaded when needed and processed files (`*.bin`, `*.npy`) are rebuilt — verify a rebuild with the fingerprint (`prepare poetry --expect`). Checkpoints (`*.pt`) stay on Drive. Nothing over GitHub's per-file limits (50 MB warning, 100 MB hard).
