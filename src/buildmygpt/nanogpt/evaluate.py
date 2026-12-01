"""評估任務模型（例如「內文 → 標題」），並拿搜尋引擎的老方法當對手。

  buildmygpt complete runs/<run> --text "…內文…"     # 用模型完成一筆
  buildmygpt evaluate runs/<run> [-n 300]             # 在 val 上跟標準答案比

比對方式：把標題切成字元 bigram（去掉標點與空白），跟標準答案的 bigram 集合算 precision / recall / F1，
另外附上字元 unigram F1 與完全命中率。對手（baseline）：
- tfidf：從內文挑 TF-IDF 最高的幾個字元 bigram 當標題（傳統「抽關鍵字」的做法，IDF 從 train 的內文算）
- most_common：永遠回答 train 裡最常見的標題（看模型是不是只會背一個萬用標題）
"""
import collections
import json
import math
import os
import pickle
import unicodedata


def _clean(s):
    s = s.replace("<unk>", "")  # 罕見字解碼後的佔位符，不是真的字，不參與比對
    return [c for c in s if not (unicodedata.category(c)[0] in "PZC" or c.isspace())]


def bigrams(s):
    c = _clean(s)
    return {c[i] + c[i + 1] for i in range(len(c) - 1)} or set(c)


def prf(pred, ref):
    if not pred or not ref:
        return 0.0, 0.0, 0.0
    hit = len(pred & ref)
    p, r = hit / len(pred), hit / len(ref)
    return p, r, (2 * p * r / (p + r) if hit else 0.0)


class TfidfTitle:
    """從輸入挑 TF-IDF 最高的 k 個 bigram。k = train 標題 bigram 數的中位數。"""

    def __init__(self, train_inputs, train_outputs):
        self.n = len(train_inputs)
        self.df = collections.Counter()
        for t in train_inputs:
            self.df.update(bigrams(t))
        lens = sorted(len(bigrams(o)) for o in train_outputs)
        self.k = max(1, lens[len(lens) // 2])

    def __call__(self, text):
        c = _clean(text)
        tf = collections.Counter(c[i] + c[i + 1] for i in range(len(c) - 1))
        score = {g: n * math.log((1 + self.n) / (1 + self.df[g])) for g, n in tf.items()}
        return " ".join(sorted(score, key=lambda g: (-score[g], g))[: self.k])


def _decode_pairs(data_dir, split, meta, decode):
    import numpy as np

    from ..data.pairs import load_pairs

    np_dtype = np.uint16 if meta["vocab_size"] < 65536 else np.uint32
    toks, idx = load_pairs(data_dir, split, np_dtype)
    end = meta["pairs"]["end"]
    return [(decode(toks[s:ps].tolist()), decode(toks[os_:e].tolist()).split(end)[0]) for s, ps, os_, e in idx.tolist()]


def load_task_model(run_dir, data_dir=None, device=None):
    import torch

    from .model import GPT, GPTConfig
    from .train import load_codec

    device = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ckpt = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location=device)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    model.eval().to(device)
    data_dir = data_dir or ckpt["config"]["data_dir"]
    if not os.path.exists(os.path.join(data_dir, "meta.pkl")) and os.path.exists(os.path.join(run_dir, "meta.pkl")):
        data_dir = run_dir  # 從 Colab 帶回來的 run：詞典在 run 目錄（evaluate 另外需要 pairs 檔，請先在本機 prepare）
    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    if "pairs" not in meta:
        raise ValueError(f"{data_dir}/meta.pkl has no pairs info (not a task dataset)")
    encode, decode = load_codec(meta)
    return model, meta, encode, decode, data_dir, device


def complete_cli(run_dir, text, data_dir=None, temperature=0.0, num=1, max_tokens=48, form=None, rep_penalty=1.0,
                 seed=None, header_lines=0, prefix="", match_input=False, pingze=False):
    import torch

    from .tasks import complete

    model, meta, encode, decode, _, device = load_task_model(run_dir, data_dir)
    if seed is not None:
        torch.manual_seed(seed)
    if match_input:  # 對聯：下聯的字數、標點跟上聯一樣，而且不重複上聯的字
        from . import constrained
        if "stoi" not in meta:
            raise SystemExit("--match-input needs a character-level vocabulary")
        pattern = constrained.match_pattern(text)
        ids = encode(text.strip())[: max(model.config.block_size - len(encode(meta["pairs"]["prompt"])) - len(pattern) - 2, 1)]
        ids += encode(meta["pairs"]["prompt"])
        x = torch.tensor([ids] * num, dtype=torch.long, device=device)
        allow = None
        if pingze:   # 對聯平仄：每句第 2、4、6 個字和句尾跟上聯相反，最後一個字是平聲
            from ..data import pingze as pz
            up = text.strip()
            tbl = pz.table()
            if tbl.get(up.rstrip("，。？！；、")[-1:]) == pz.PING:
                print(f"note: 上聯「{up}」以平聲收尾；對聯通常上聯收仄、下聯收平（是不是拿下聯當上聯了？）")
            vocab = [c for c in meta["stoi"] if isinstance(c, str) and len(c) == 1]
            allow = {k: [c for c in vocab if pz.fits(c, want, tbl)] for k, want in pz.rule(up, tbl).items()}
        outs = constrained.generate(model, x, len(pattern), meta["stoi"], meta["itos"], None, title=False,
                                    temperature=temperature, top_k=50 if temperature else None, rep_penalty=rep_penalty,
                                    pattern=pattern, avoid="".join(sorted(set(text))), allow=allow)
        for o in outs:
            print(f"{o}    {pz.tones(o, tbl)}" if pingze else o)
        return outs
    if form:  # 輸出是「[說明行\n]詩題\n內文」：生成時就限制格式，一次產生 num 首
        from . import constrained
        if "stoi" not in meta:
            raise SystemExit("--form needs a character-level vocabulary (prepare text / poetry with --tokenizer char)")
        p_ids = encode(meta["pairs"]["prompt"])
        room = 40 + header_lines * (constrained.MAX_HEADER + 1)
        pre = encode(prefix) if prefix else []
        ids = encode(text)[: max(model.config.block_size - len(p_ids) - len(pre) - room, 1)] + p_ids + pre
        x = torch.tensor([ids] * num, dtype=torch.long, device=device)
        outs = constrained.generate(model, x, max_tokens, meta["stoi"], meta["itos"], form, title=True,
                                    temperature=temperature, top_k=50 if temperature else None, rep_penalty=rep_penalty,
                                    header=header_lines, start=prefix)   # prefix 算輸出的一部分（例如已經寫好詩題）
        outs = [prefix + o for o in outs]
        for o in outs:
            print(o + ("\n" if num > 1 else ""))
        return outs
    outs = []
    for _ in range(num):
        with torch.no_grad():
            outs.append(complete(model, encode, decode, text, meta["pairs"]["prompt"], meta["pairs"]["end"],
                                 max_new_tokens=max_tokens, temperature=temperature,
                                 top_k=50 if temperature else None, device=device, prefix=prefix))
        print(outs[-1])
    return outs


def evaluate(run_dir, n=300, split="val", data_dir=None, json_out=None, show=10):
    import torch

    from .tasks import complete

    model, meta, encode, decode, data_dir, device = load_task_model(run_dir, data_dir)
    train = _decode_pairs(data_dir, "train", meta, decode)
    rows = _decode_pairs(data_dir, split, meta, decode)[:n]
    tfidf = TfidfTitle([i for i, _ in train], [o for _, o in train])
    most_common = collections.Counter(o for _, o in train).most_common(1)[0][0]

    systems = {"model": [], "tfidf": [], "most_common": []}
    examples = []
    for inp, ref in rows:
        with torch.no_grad():
            gen = complete(model, encode, decode, inp, meta["pairs"]["prompt"], meta["pairs"]["end"], device=device)
        outs = {"model": gen, "tfidf": tfidf(inp), "most_common": most_common}
        for name, out in outs.items():
            p, r, f = prf(bigrams(out), bigrams(ref))
            uf = prf(set(_clean(out)), set(_clean(ref)))[2]
            systems[name].append((p, r, f, uf, float(out.strip() == ref.strip())))
        examples.append({"input": inp[:120], "reference": ref, **outs})

    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    gens = [ex["model"] for ex in examples]
    top = collections.Counter(gens).most_common(3)
    result = {"run": run_dir, "split": split, "n": len(rows), "tfidf_k": tfidf.k, "most_common_title": most_common,
              "model_distinct_outputs": len(set(gens)), "model_top_outputs": top,
              "metrics": {name: dict(zip(["bigram_p", "bigram_r", "bigram_f1", "unigram_f1", "exact"],
                                         [round(mean([v[i] for v in vals]), 4) for i in range(5)]))
                          for name, vals in systems.items()},
              "examples": examples[:show]}
    print(f"{split}: {len(rows)} examples   (bigram = 字元 bigram 集合比對；tfidf 取 {tfidf.k} 個 bigram)")
    print(f"{'system':<12} {'bigram P':>9} {'bigram R':>9} {'bigram F1':>10} {'unigram F1':>11} {'exact':>7}")
    for name, m in result["metrics"].items():
        print(f"{name:<12} {m['bigram_p']:>9.3f} {m['bigram_r']:>9.3f} {m['bigram_f1']:>10.3f} {m['unigram_f1']:>11.3f} {m['exact']:>7.3f}")
    print(f"\nmodel wrote {len(set(gens))} distinct titles for {len(rows)} inputs; most frequent: "
          + ", ".join(f"{t} ×{n}" for t, n in top))
    print()
    for ex in examples[:show]:
        print(f"input:       {ex['input'][:60].replace(chr(10), ' / ')}")
        print(f"reference:   {ex['reference']}\nmodel:       {ex['model']}\ntfidf:       {ex['tfidf']}\n")
    json_out = json_out or os.path.join(run_dir, f"eval_{split}.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"saved {json_out}")
    return result
