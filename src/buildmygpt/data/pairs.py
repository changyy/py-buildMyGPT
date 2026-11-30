"""「輸入 → 輸出」配對資料（例如 內文 → 標題），給任務微調（SFT）用。

每筆資料存成一段 token：input + prompt + output + end，訓練時 loss 只算 output + end。
檔案（與 LM 語料放在同一個 data_dir，共用 meta.pkl 的詞典）：
  pairs_train.bin / pairs_val.bin       token ids（與 train.bin 相同 dtype）
  pairs_train.idx.npy / pairs_val.idx.npy  int64 (N, 4)：start, prompt_start, output_start, end
meta.pkl 會多一個 "pairs": {"prompt": ..., "end": ...}

通用格式（buildmygpt prepare pairs）：JSONL，每行 {"input": "...", "output": "...", "split": "train"|"val"(可省略)}
"""
import hashlib
import json
import os
import pickle

DEFAULT_PROMPT = "\n標題："
DEFAULT_END = "\n"


def hash_split(key: str, val_percent: float) -> str:
    """用 md5 決定 train / val：同一個 key 永遠落在同一邊，重跑結果可重現。"""
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 10000
    return "val" if h < val_percent * 100 else "train"


def write_pairs(out_dir, examples, encode, np_dtype, prompt=DEFAULT_PROMPT, end=DEFAULT_END):
    """examples: iterable of (split, input_text, output_text)。回傳每個 split 的筆數。"""
    import numpy as np

    p_ids, e_ids = encode(prompt), encode(end)
    buf = {"train": [], "val": []}
    idx = {"train": [], "val": []}
    for split, inp, out in examples:
        ids_in, ids_out = encode(inp), encode(out)
        toks = buf[split]
        start = len(toks)
        toks.extend(ids_in)
        p_start = len(toks)
        toks.extend(p_ids)
        o_start = len(toks)
        toks.extend(ids_out)
        toks.extend(e_ids)
        idx[split].append((start, p_start, o_start, len(toks)))
    counts = {}
    for split in ("train", "val"):
        np.array(buf[split], dtype=np_dtype).tofile(os.path.join(out_dir, f"pairs_{split}.bin"))
        np.save(os.path.join(out_dir, f"pairs_{split}.idx.npy"), np.array(idx[split], dtype=np.int64).reshape(-1, 4))
        counts[split] = len(idx[split])
    return counts


def load_pairs(data_dir, split, np_dtype):
    import numpy as np

    toks = np.fromfile(os.path.join(data_dir, f"pairs_{split}.bin"), dtype=np_dtype)
    idx = np.load(os.path.join(data_dir, f"pairs_{split}.idx.npy"))
    return toks, idx


def prepare_from_jsonl(path, out, meta_path, prompt=DEFAULT_PROMPT, end=DEFAULT_END, val_percent=5.0):
    """通用：JSONL 配對 → pairs_*.bin，詞典沿用既有的 meta.pkl（通常是預訓練語料的那份）。"""
    import numpy as np

    from ..nanogpt.train import load_codec

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    if "stoi" not in meta:
        raise ValueError("prepare pairs currently supports char-level meta.pkl (with stoi)")
    encode, _ = load_codec(meta)
    missing = sorted({c for c in prompt + end if c not in meta["stoi"]})
    if missing:
        raise ValueError(f"prompt/end characters not in vocabulary: {missing} — pick a prompt made of known characters")
    np_dtype = np.uint16 if meta["vocab_size"] < 65536 else np.uint32

    examples, unk = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            inp, outp = r["input"].strip(), r["output"].strip()
            if not inp or not outp:
                continue
            if end in outp:
                raise ValueError(f"an output contains the end marker {end!r} — pick another --end (e.g. $'\\n\\n' for multi-line outputs)")
            split = r.get("split") or hash_split(inp + "\x00" + outp, val_percent)
            unk += sum(c not in meta["stoi"] for c in outp)
            examples.append((split, inp, outp))
    os.makedirs(out, exist_ok=True)
    counts = write_pairs(out, examples, encode, np_dtype, prompt, end)
    meta = dict(meta, pairs={"prompt": prompt, "end": end})
    with open(os.path.join(out, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    stats = {"pairs_train": counts["train"], "pairs_val": counts["val"], "output_unknown_chars": unk,
             "prompt": prompt, "end": end}
    print(stats)
    return stats
