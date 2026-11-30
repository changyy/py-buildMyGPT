# scripts

| script | what it does |
|---|---|
| `quickstart.sh [--quick]` | whole local pipeline: doctor → micrograd / attention checks → tiny shakespeare → train → `keep_run.sh` |
| `title_demo.sh [--quick]` | 全唐詩 poem → title: prepare → pretrain → fine-tune → evaluate vs TF-IDF → `notes/06_title_task/` |
| `keep_run.sh <run> [notes_subdir]` | copy `runs/<run>/{log.jsonl,sample.txt}` into `notes/<subdir>/<run>/` + `summary.md` (JOURNAL draft) |
| `a100_roundtrip.sh push [dataset]` / `pull <run> [--ckpt]` | Google Drive up/down via rclone; `pull` ends with `keep_run.sh <run> 05_a100` |

Add your own helpers here. For **your own corpus**, start with `buildmygpt prepare text --input <file|dir> --out data/<name>`
(.txt / .md, split by document, fingerprinted); write a script only when your data needs custom parsing.

## Dataset format (for custom scripts)

`buildmygpt train` reads `data_dir/`:

| file | content |
|---|---|
| `train.bin`, `val.bin` | token ids as raw `uint16` (`uint32` if `vocab_size >= 65536`), e.g. `np.array(ids, dtype=np.uint16).tofile(...)` |
| `meta.pkl` | `{"vocab_size": int, "stoi": {char: id}, "itos": {id: char}}` for char-level, or `{"vocab_size": int, "encoding": "gpt2"}` for a tiktoken BPE |

Minimal char-level example:

```python
import pickle, numpy as np
text = open("my_corpus.txt", encoding="utf-8").read()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
ids = np.array([stoi[c] for c in text], dtype=np.uint16); n = int(len(ids) * 0.9)
ids[:n].tofile("data/my_corpus/train.bin"); ids[n:].tofile("data/my_corpus/val.bin")
pickle.dump({"vocab_size": len(chars), "stoi": stoi, "itos": dict(enumerate(chars))}, open("data/my_corpus/meta.pkl", "wb"))
```

Then `buildmygpt tokenizers my_corpus.txt` to compare tokenizers, and
`buildmygpt train text_char_mac data_dir=data/my_corpus out_dir=runs/my_corpus_mac` for a first run.

## Your own task (input → output)

1. Pretrain on your corpus (`prepare text` or the dataset format above), e.g. `data/my_corpus`.
2. Write the task as JSONL, one example per line; add `"split": "val"` to pin the split to the one your corpus used,
   otherwise it is decided by a hash (keep val examples out of the pretraining corpus, or the evaluation is leaked):
   ```json
   {"input": "article body …", "output": "its title", "split": "train"}
   ```
3. `buildmygpt prepare pairs --jsonl my_pairs.jsonl --meta data/my_corpus/meta.pkl --out data/my_corpus --prompt $'\n標題：'`
   (the prompt's characters must exist in the corpus vocabulary; if an output spans lines, e.g. a poem, add
   `--end $'\n\n'` and use `complete --max-tokens 80`)
4. Fine-tune and evaluate:
   ```bash
   buildmygpt train configs/tang_title_mac.py data_dir=data/my_corpus out_dir=runs/my_title \
       init_ckpt=runs/my_corpus_mac/ckpt.pt
   buildmygpt evaluate runs/my_title
   buildmygpt complete runs/my_title --file article.txt
   ```
