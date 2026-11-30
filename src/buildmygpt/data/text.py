"""你自己的文字資料 → 字元級語料：一個文字檔，或一個資料夾的 .txt / .md。

  buildmygpt prepare text --input notes/ --out data/mytext            # 資料夾：每個檔案是一份文件
  buildmygpt prepare text --input book.txt --out data/book            # 單一檔案：以空行分段，每段是一份文件
  buildmygpt train text_char_mac data_dir=data/mytext out_dir=runs/mytext_mac

規則：
- train / val 以「文件」為單位、依 key 的 md5 切分（資料夾 = 相對路徑，單檔 = 段落內容），
  同一份文件不會兩邊都有，val loss 才是「沒看過的文字」；重跑結果一樣。
- .md 預設做輕度清理：拿掉 YAML / TOML front matter、``` 程式碼區塊、圖片、HTML tag，連結只留文字；--raw 保留原文。
- 字元級詞典只看 train；出現次數 < --min-freq 的字變成 <unk>（id 0）。
  詞典另外補上 prepare pairs 預設 prompt 的字（與 --extra-chars），之後微調任務可以直接沿用這份 meta.pkl。
- stats.json 記錄來源與產出檔的 sha256 指紋；--expect <舊的 stats.json> 驗證重建一字不差。
"""
import collections
import hashlib
import json
import os
import pickle
import re

from .pairs import DEFAULT_END, DEFAULT_PROMPT, hash_split

EXTENSIONS = (".txt", ".md", ".markdown")
SEP = "\n\n"
MIN_DOC_CHARS = 1

RE_FRONT = re.compile(r"\A(?:---\n.*?\n---|\+\+\+\n.*?\n\+\+\+)\n", re.S)
RE_CODE = re.compile(r"^```.*?^```[^\n]*$", re.S | re.M)
RE_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
RE_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
RE_TAG = re.compile(r"<[^>]+>")


def clean_markdown(md: str) -> str:
    body = RE_FRONT.sub("", md)
    for rx, rep in ((RE_CODE, ""), (RE_IMG, ""), (RE_LINK, r"\1"), (RE_TAG, "")):
        body = rx.sub(rep, body)
    return re.sub(r"\n{3,}", "\n\n", body)


def _read(path: str) -> str:
    text = open(path, encoding="utf-8", errors="replace").read()
    return text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")


def list_files(inputs, extensions=EXTENSIONS):
    """回傳 [(檔案路徑, 切分用的 key)]，依 key 排序，結果與檔案系統的列舉順序無關。"""
    files = []
    for src in inputs:
        if os.path.isdir(src):
            for root, dirs, names in os.walk(src):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for n in names:
                    if n.lower().endswith(extensions) and not n.startswith("."):
                        p = os.path.join(root, n)
                        files.append((p, os.path.relpath(p, src).replace(os.sep, "/")))
        elif os.path.isfile(src):
            files.append((src, os.path.basename(src)))
        else:
            raise SystemExit(f"input not found: {src}")
    return sorted(files, key=lambda f: f[1])


def load_documents(inputs, raw=False, extensions=EXTENSIONS):
    """回傳 (documents, files)：documents 是 [(key, text)]。只有一個檔案時以空行分段。"""
    files = list_files(inputs, extensions)
    if not files:
        raise SystemExit(f"no {'/'.join(extensions)} files in {', '.join(inputs)}")
    docs = []
    for path, key in files:
        text = _read(path)
        if not raw and path.lower().endswith((".md", ".markdown")):
            text = clean_markdown(text)
        docs.append((key, text.strip()))
    if len(files) == 1:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", docs[0][1])]
        docs = [(p, p) for p in paragraphs]  # 用內容當 key：增刪段落不會讓其他段落換邊，重複段落落在同一邊
    return [(k, t) for k, t in docs if len(t) >= MIN_DOC_CHARS], [p for p, _ in files]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check(fp, expected, label):
    bad = sorted(k for k in expected if fp.get(k) != expected[k])
    if bad:
        print(f"FINGERPRINT MISMATCH vs {label}: {', '.join(bad)} — the data differs; numbers will not be comparable")
        return False
    print(f"fingerprint OK: identical to {label}")
    return True


TOKENIZERS = ("char", "gpt2", "cl100k_base", "o200k_base")


def _bpe_ids(split, name, one_file=False):
    """tiktoken BPE：每份文件各自編碼，後面接 <|endoftext|>（跟 nanoGPT 的 openwebtext 一樣），文件之間不會黏在一起。
    只有一個檔案時，段落是同一份文件的一部分：段落之間照字元級的做法用空行接起來，最後才接 <|endoftext|>。"""
    import numpy as np
    import tiktoken

    enc = tiktoken.get_encoding(name)
    np_dtype = np.uint16 if enc.n_vocab < 65536 else np.uint32
    ids = {}
    for s in ("train", "val"):
        toks = []
        for doc in ([SEP.join(split[s]) + SEP] if one_file else split[s]):
            toks.extend(enc.encode_ordinary(doc))
            toks.append(enc.eot_token)
        ids[s] = np.array(toks, dtype=np_dtype)
    return enc, ids


def prepare(inputs, out, val_percent=5.0, min_freq=1, raw=False, extra_chars="", expect=None, tokenizer="char"):
    import numpy as np

    if tokenizer not in TOKENIZERS:
        raise SystemExit(f"--tokenizer must be one of {', '.join(TOKENIZERS)}, got {tokenizer!r}")
    if tokenizer != "char" and (min_freq != 1 or extra_chars):
        raise SystemExit("--min-freq / --extra-chars only apply to --tokenizer char (a BPE vocabulary is fixed)")

    if isinstance(inputs, str):
        inputs = [inputs]
    expected = None
    if expect:  # 先讀：expect 常常就是 out 裡即將被覆寫的 stats.json
        expected = json.load(open(expect, encoding="utf-8")).get("fingerprint")
        if not expected:
            raise SystemExit(f"{expect} has no fingerprint to compare with")
    docs, files = load_documents(inputs, raw=raw)
    split = {"train": [], "val": []}
    for key, text in docs:
        split[hash_split(key, val_percent)].append(text)
    if not split["train"]:
        raise SystemExit("no training text: every document landed in val — lower --val-percent or add more documents")
    if not split["val"]:  # 文件太少時，至少留最後一份當 val，否則 val loss 無從算起
        if len(split["train"]) < 2:
            raise SystemExit("need at least two documents (files, or blank-line separated paragraphs) to split train / val")
        split["val"].append(split["train"].pop())
    text = {s: SEP.join(split[s]) + SEP for s in ("train", "val")}
    if tokenizer != "char":
        return _prepare_bpe(inputs, out, split, text, files, tokenizer, val_percent, raw, expected, expect)

    cnt = collections.Counter(text["train"])
    reserved = set(DEFAULT_PROMPT + DEFAULT_END + extra_chars)
    chars = ["<unk>"] + sorted(({c for c, n in cnt.items() if n >= min_freq} | reserved) - {"<unk>"})
    stoi = {c: i for i, c in enumerate(chars)}
    np_dtype = np.uint16 if len(chars) < 65536 else np.uint32
    ids = {s: np.array([stoi.get(c, 0) for c in text[s]], dtype=np_dtype) for s in ("train", "val")}

    os.makedirs(out, exist_ok=True)
    for s in ("train", "val"):
        ids[s].tofile(os.path.join(out, f"{s}.bin"))
    with open(os.path.join(out, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": len(chars), "stoi": stoi, "itos": dict(enumerate(chars))}, f)

    fp = {"source": _sha256(b"".join(_sha256(open(p, "rb").read()).encode() for p in files)),
          "vocab": _sha256("\n".join(chars).encode("utf-8"))}
    for s in ("train", "val"):
        fp[f"{s}.bin"] = _sha256(ids[s].astype("<u4").tobytes())
    stats = {
        "source": "prepare text " + " ".join(inputs), "files": len(files),
        "split_by": "paragraph" if len(files) == 1 else "file",
        "docs_train": len(split["train"]), "docs_val": len(split["val"]),
        "chars_train": len(text["train"]), "chars_val": len(text["val"]),
        "vocab_size": len(chars), "distinct_chars_train": len(cnt), "min_freq": min_freq,
        "unk_rate_val": round(float((ids["val"] == 0).mean()), 6) if ids["val"].size else 0.0,
        "val_percent": val_percent, "markdown_cleaned": not raw,
        "fingerprint": fp,
    }
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "fingerprint"}, ensure_ascii=False, indent=2))
    if stats["chars_train"] < 100_000:
        print(f"note: {stats['chars_train']:,} training characters is small — expect the model to memorise quickly; "
              "use a small model, dropout and early stopping (early_stop_patience)")
    if expected and not _check(fp, expected, expect):
        raise SystemExit(1)
    return stats


def _prepare_bpe(inputs, out, split, text, files, name, val_percent, raw, expected, expect):
    enc, ids = _bpe_ids(split, name, one_file=len(files) == 1)
    os.makedirs(out, exist_ok=True)
    for s in ("train", "val"):
        ids[s].tofile(os.path.join(out, f"{s}.bin"))
    with open(os.path.join(out, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": enc.n_vocab, "encoding": name}, f)
    fp = {"source": _sha256(b"".join(_sha256(open(p, "rb").read()).encode() for p in files)),
          "vocab": _sha256(f"tiktoken:{name}:{enc.n_vocab}".encode("utf-8"))}
    for s in ("train", "val"):
        fp[f"{s}.bin"] = _sha256(ids[s].astype("<u4").tobytes())
    stats = {
        "source": "prepare text " + " ".join(inputs), "files": len(files),
        "split_by": "paragraph" if len(files) == 1 else "file",
        "docs_train": len(split["train"]), "docs_val": len(split["val"]),
        "chars_train": len(text["train"]), "chars_val": len(text["val"]),
        "tokenizer": name, "vocab_size": enc.n_vocab,
        "tokens_train": int(ids["train"].size), "tokens_val": int(ids["val"].size),
        "chars_per_token": round(len(text["train"]) / max(1, ids["train"].size), 3),
        "val_percent": val_percent, "markdown_cleaned": not raw,
        "fingerprint": fp,
    }
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "fingerprint"}, ensure_ascii=False, indent=2))
    if stats["tokens_train"] < 100_000:
        print(f"note: {stats['tokens_train']:,} training tokens is small for a {enc.n_vocab:,}-token vocabulary — most "
              "BPE tokens are never seen; --tokenizer char suits small corpora better")
    if expected and not _check(fp, expected, expect):
        raise SystemExit(1)
    return stats
