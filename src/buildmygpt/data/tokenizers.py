"""N-gram（字元 unigram / bigram）vs BPE（tiktoken）在同一份語料上的比較。

搜尋引擎做中文索引常用 unigram + bigram；LLM 用 BPE。量化取捨：
- vocab 大小 → embedding / lm_head 參數量 = vocab × n_embd
- 平均每字幾個 token → 同樣 block_size 能看多遠、同樣算力吃多少字
- 長尾（出現 < 3 次的 token 數）→ 模型學不到的部分
表格中 � 代表該 token 只是某個多位元組 UTF-8 字元的一部分（BPE 以 byte 為單位）。
"""
import json
from collections import Counter

ENCODINGS = ("gpt2", "cl100k_base", "o200k_base")


def compare(path, n_embd=384, example="今天用 Colab 的 A100 來訓練自己的語言模型", json_out=None):
    import tiktoken

    text = open(path, encoding="utf-8").read()
    n = len(text)
    rows = []
    uni = Counter(text)
    rows.append(("char unigram", len(uni), n, sum(1 for v in uni.values() if v < 3)))
    bi = Counter(text[i:i + 2] for i in range(n - 1))
    rows.append(("char bigram", len(bi), n // 2, sum(1 for v in bi.values() if v < 3)))
    for name in ENCODINGS:
        enc = tiktoken.get_encoding(name)
        ids = enc.encode(text, disallowed_special=())
        cnt = Counter(ids)
        rows.append((f"BPE {name}", enc.n_vocab, len(ids), sum(1 for v in cnt.values() if v < 3)))
    print(f"corpus: {path}  chars={n:,}  n_embd={n_embd}\n")
    hdr = f"{'tokenizer':18s} {'vocab':>9s} {'tokens':>11s} {'tok/char':>8s} {'emb params(M)':>14s} {'rare(<3)':>9s}"
    print(hdr)
    print("-" * len(hdr))
    result = []
    for name, v, t, rare in rows:
        print(f"{name:18s} {v:9,d} {t:11,d} {t / n:8.3f} {v * n_embd / 1e6:14.2f} {rare:9,d}")
        result.append({"tokenizer": name, "vocab": v, "tokens": t, "tok_per_char": round(t / n, 4),
                       "emb_params_M": round(v * n_embd / 1e6, 3), "rare_lt3": rare})
    if example:
        print("\nexample:", example)
        for name in ENCODINGS:
            enc = tiktoken.get_encoding(name)
            ids = enc.encode(example)
            shown = [enc.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in ids]
            print(f"  {name:12s} {len(ids):2d} tokens: {' | '.join(shown)}")
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump({"corpus": path, "chars": n, "n_embd": n_embd, "rows": result}, f, indent=2)
    return result
