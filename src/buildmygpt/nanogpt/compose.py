"""用詩題請模型寫詩：一次產生多首候選，再像搜尋引擎排序結果一樣挑出最好的。

  buildmygpt compose runs/<run> --title 夜雨思歸 --imagery 夜雨,孤燈,故園 --form 五言絕句

排序分數（0～1，加權後相加）：
- form         格式：句數、每句字數符不符合要求（五言 / 七言、絕句 / 律詩），像結構化欄位比對
- imagery      扣題：要求的意象出現多少（整詞 1 分、只出現其中的字 0.5 分），像 query term 命中率
- originality  原創：有幾句「不是」語料原文；語料的每一句先建成索引（set），查詢 O(1)，像 inverted index 查重
- fluency      通順：模型自己對這首詩的平均 loss，越低越通順；在這一批候選之間做 min-max 正規化
另外有重複懲罰：同一句出現兩次、或同一個字連續三次以上，直接扣分。
"""
import math
import os
import pickle
import re

FORMS = {  # 名稱: (每句字數, 句數)。語料每行是一聯「上句，下句。」，所以 4 句 = 2 行
    "五言絕句": (5, 4), "七言絕句": (7, 4), "五言律詩": (5, 8), "七言律詩": (7, 8),
    "五言": (5, None), "七言": (7, None), "any": (None, None),
}
WEIGHTS = {"form": 0.35, "imagery": 0.25, "originality": 0.2, "fluency": 0.2}
RE_CLAUSE = re.compile(r"[，。？！；、\n]")


def clauses(poem):
    return [c for c in RE_CLAUSE.split(poem) if c.strip()]


def parse_poem(text):
    """候選文字 → 第一首詩的內文（遇到空行或下一個詩題就停）。"""
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            if lines:
                break
            continue
        if not RE_CLAUSE.search(line) and lines:   # 沒有標點的一行 = 下一首的詩題
            break
        if RE_CLAUSE.search(line):
            lines.append(line)
    # 字數上限到了被截斷的最後一行（沒有以句號／問號／驚嘆號結尾）不算數
    while lines and not lines[-1].endswith(("。", "？", "！")):
        lines.pop()
    return "\n".join(lines)


def score_form(poem, form):
    size, count = FORMS[form]
    cs = clauses(poem)
    if not cs:
        return 0.0
    if size is None:  # any：句長一致、而且是 5 或 7、偶數句
        lengths = {len(c) for c in cs}
        return 1.0 if len(lengths) == 1 and lengths <= {5, 7} and len(cs) % 2 == 0 else 0.3 if lengths <= {5, 7} else 0.0
    right = sum(len(c) == size for c in cs) / len(cs)
    if count is None:
        return right
    return right * (1.0 if len(cs) == count else max(0.0, 1 - abs(len(cs) - count) / count))


def score_imagery(poem, imagery):
    if not imagery:
        return None
    total = 0.0
    for term in imagery:
        total += 1.0 if term in poem else 0.5 if any(ch in poem for ch in term) else 0.0
    return total / len(imagery)


def score_originality(poem, index):
    if index is None:
        return None
    cs = [c for c in clauses(poem) if len(c) >= 4]
    return 1.0 if not cs else sum(c not in index for c in cs) / len(cs)


def repetition_penalty(poem):
    cs = clauses(poem)
    dup = len(cs) - len(set(cs))
    runs = len(re.findall(r"(.)\1\1", poem))
    return min(1.0, 0.25 * dup + 0.25 * runs)


def build_clause_index(data_dir, decode, np_dtype):
    """把語料（train + val）的每一句放進 set：用來判斷「這句是不是原文」。"""
    import numpy as np

    index = set()
    for split in ("train", "val"):
        path = os.path.join(data_dir, f"{split}.bin")
        if os.path.exists(path):
            text = decode(np.fromfile(path, dtype=np_dtype).tolist())
            index.update(c for c in RE_CLAUSE.split(text) if len(c) >= 4)
    return index or None


def rank(candidates, form="any", imagery=None, index=None, losses=None, weights=None):
    """candidates: 詩的內文 list → 依總分排序的 list of dict。losses 與 candidates 對齊（可為 None）。"""
    weights = dict(weights or WEIGHTS)
    rows = []
    for i, poem in enumerate(candidates):
        rows.append({"i": i, "poem": poem, "form": score_form(poem, form), "imagery": score_imagery(poem, imagery),
                     "originality": score_originality(poem, index), "loss": losses[i] if losses else None,
                     "penalty": repetition_penalty(poem)})
    if losses:
        lo, hi = min(losses), max(losses)
        for r in rows:
            r["fluency"] = 1.0 if hi == lo else 1 - (r["loss"] - lo) / (hi - lo)
    else:
        for r in rows:
            r["fluency"] = None
    for r in rows:
        used = {k: w for k, w in weights.items() if r[k] is not None}
        s = sum(used.values())
        r["score"] = (sum(w * r[k] for k, w in used.items()) / s if s else 0.0) - r["penalty"]
    return sorted(rows, key=lambda r: -r["score"])


def load_model(run_dir, device=None, data_dir=None):
    """回傳 (model, encode, decode, np_dtype, data_dir, device)。"""
    import numpy as np
    import torch

    from .model import GPT, GPTConfig
    from .train import load_codec

    device = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ckpt = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location="cpu")
    model = GPT(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    model.eval().to(device)
    data_dir = data_dir or ckpt["config"]["data_dir"]
    meta_path = os.path.join(data_dir, "meta.pkl")
    if not os.path.exists(meta_path) and os.path.exists(os.path.join(run_dir, "meta.pkl")):
        meta_path = os.path.join(run_dir, "meta.pkl")
    meta = pickle.load(open(meta_path, "rb"))
    encode, decode = load_codec(meta)
    np_dtype = np.uint16 if meta["vocab_size"] < 65536 else np.uint32
    model.codec = (meta.get("stoi"), meta.get("itos"))   # 格式限制解碼需要字 ↔ 編號
    return model, encode, decode, np_dtype, data_dir, device


def generate(model, encode, decode, title, form="any", n=20, temperature=0.8, top_k=50, seed=1, start="",
             device="cpu", max_new_tokens=None, strict=False, rep_penalty=1.0, codec=None):
    """以「詩題\n」為開頭產生 n 首候選，回傳 (candidates, losses)。losses 是每首內文的平均 loss（通順度）。"""
    import torch

    prompt = f"{title}\n{start}"
    ids = encode(prompt)
    size, count = FORMS[form]
    max_new = max_new_tokens or ((size or 7) + 1) * (count or 8) + 8
    torch.manual_seed(seed)
    x = torch.tensor([ids] * n, dtype=torch.long, device=device)
    if strict:  # 格式限制解碼：生成時就保證每句字數與標點（見 constrained.py）
        from . import constrained
        stoi, itos = codec or model.codec
        if not stoi:
            raise SystemExit("--strict needs a character-level vocabulary (meta.pkl with stoi)")
        bodies = constrained.generate(model, x, max_new, stoi, itos, form, title=False, temperature=temperature,
                                      top_k=top_k, rep_penalty=rep_penalty, start=start)
        candidates = [parse_poem(start + b) for b in bodies]
    else:
        with torch.no_grad():
            y = model.generate(x, max_new, temperature=temperature, top_k=top_k)
        # 候選 = 指定的開頭 + 模型接著寫的部分，再切出第一首詩
        candidates = [parse_poem(start + decode(row[len(ids):])) for row in y.tolist()]

    # 通順度：以「詩題 + 內文」為輸入，算內文每個字的平均 loss
    losses = []
    head = len(encode(title + "\n"))           # 詩題 + 換行的長度：只算內文部分的 loss
    with torch.no_grad():
        for poem in candidates:
            full = encode(f"{title}\n{poem}")[: model.config.block_size + 1]
            if len(full) - head < 2:
                losses.append(99.0)            # 幾乎沒寫出東西：通順度墊底
                continue
            t = torch.tensor(full, dtype=torch.long, device=device)[None]
            logits, _ = model(t[:, :-1], t[:, 1:])  # 帶 targets 時回傳每個位置的 logits
            logp = torch.log_softmax(logits.float(), dim=-1)[0]
            target = t[0, 1:]
            nll = -logp[head - 1:].gather(-1, target[head - 1:, None]).squeeze(-1)
            losses.append(float(nll.mean()))
    return candidates, losses


def compose(run_dir, title, imagery=None, form="any", n=20, temperature=0.8, top_k=50, seed=1, start="",
            device=None, data_dir=None, max_new_tokens=None, strict=False, rep_penalty=1.0):
    if form not in FORMS:
        raise SystemExit(f"unknown form {form!r}; choose from {', '.join(FORMS)}")
    model, encode, decode, np_dtype, data_dir, device = load_model(run_dir, device, data_dir)
    candidates, losses = generate(model, encode, decode, title, form, n, temperature, top_k, seed, start, device,
                                  max_new_tokens, strict=strict, rep_penalty=rep_penalty)
    index = build_clause_index(data_dir, decode, np_dtype) if os.path.exists(os.path.join(data_dir, "train.bin")) else None
    return rank(candidates, form=form, imagery=imagery, index=index, losses=losses), index is not None


def print_ranked(rows, title, top=3, has_index=True):
    fmt = lambda v: " -  " if v is None else f"{v:.2f}"  # noqa: E731
    print(f"{len(rows)} candidates for 「{title}」, ranked (score = weighted form / imagery / originality / fluency − repetition)")
    print(f"{'#':>2} {'score':>6} {'form':>5} {'img':>5} {'orig':>5} {'flu':>5} {'rep':>5}  first line")
    for i, r in enumerate(rows, 1):
        first = r["poem"].split("\n")[0][:24]
        print(f"{i:>2} {r['score']:>6.2f} {fmt(r['form']):>5} {fmt(r['imagery']):>5} {fmt(r['originality']):>5} "
              f"{fmt(r['fluency']):>5} {r['penalty']:>5.2f}  {first}")
    if not has_index:
        print("(originality not scored: the corpus train.bin/val.bin is not available locally — run buildmygpt prepare)")
    for i, r in enumerate(rows[:top], 1):
        print(f"\n#{i}  {title}\n{r['poem']}")
