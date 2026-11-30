"""對聯配對：律詩的頷聯、頸聯（第 3–4、5–6 句）照格律必須對仗，拿來當「上聯 → 下聯」。

  buildmygpt prepare poetry                 # 先有 data/tang：詞典 ＋ 預訓練語料
  buildmygpt prepare couplets               # → data/tang_couplet：上聯 + \\n下聯： + 下聯 + \\n
  buildmygpt train tang_couplet_mac         # 從 tang_char_mac 接著微調
  buildmygpt complete runs/tang_couplet_mac --text 春風送暖 --match-input

只用中間兩聯：首聯、尾聯不一定對仗。只收五言、七言律詩（四行、每句字數相同、沒有缺字 □），相同的對聯只留一份。
切分沿用 prepare poetry 的 hash_split(詩的 id)：val 的對聯來自預訓練時也沒看過的詩，評估不會洩漏。
資料來源 chinese-poetry（MIT），全唐詩本身是公有領域。
"""
import json
import os
import pickle
import re

from .pairs import hash_split, write_pairs
from .poetry import COLLECTIONS, COMMIT, COUPLET_PROMPT, _check, _sha256, load_poems

PROMPT = COUPLET_PROMPT
END = "\n"
RE_COUPLET = re.compile(r"([^，。？！；\n]+)，([^，。？！；\n]+)[。？！]")


def extract(poems):
    """律詩 → [(詩的 id, 上聯, 下聯)]，依詩的順序，重複的對聯只留第一次出現的。"""
    seen, rows = set(), []
    for p in poems:
        lines = p["body"].split("\n")
        if len(lines) != 4 or "□" in p["body"]:
            continue
        m = [RE_COUPLET.fullmatch(line) for line in lines]
        if not all(m):
            continue
        size = len(m[0].group(1))
        if size not in (5, 7) or any(len(x.group(1)) != size or len(x.group(2)) != size for x in m):
            continue
        for x in m[1:3]:                       # 頷聯、頸聯
            pair = (x.group(1), x.group(2))
            if pair not in seen:
                seen.add(pair)
                rows.append((p["id"], *pair))
    return rows


def prepare(out=None, collection="tang", meta=None, val_percent=5.0, cache_dir="data/_cache/chinese-poetry",
            expect=None):
    import numpy as np

    out = out or os.path.join("data", f"{collection}_couplet")
    meta = meta or os.path.join("data", collection, "meta.pkl")
    if not os.path.exists(meta):
        raise SystemExit(f"{meta} not found — run `buildmygpt prepare poetry --collection {collection}` first "
                         "(the couplet model reuses its vocabulary)")
    expected = None
    if expect:
        expected = json.load(open(expect, encoding="utf-8")).get("fingerprint")
        if not expected:
            raise SystemExit(f"{expect} has no fingerprint to compare with")
    with open(meta, "rb") as f:
        vocab = pickle.load(f)
    if "stoi" not in vocab:
        raise SystemExit("prepare couplets needs a character-level meta.pkl (from prepare poetry)")
    stoi = vocab["stoi"]
    missing = sorted({c for c in PROMPT + END if c not in stoi})
    if missing:
        raise SystemExit(f"prompt characters not in the vocabulary: {missing}")
    encode = lambda s: [stoi.get(c, 0) for c in s]  # noqa: E731
    np_dtype = np.uint16 if vocab["vocab_size"] < 65536 else np.uint32

    rows = extract(load_poems(collection, cache_dir=cache_dir))
    if not rows:
        raise SystemExit(f"no regulated-verse couplets found in {collection}")
    examples = [(hash_split(pid, val_percent), up, down) for pid, up, down in rows]
    os.makedirs(out, exist_ok=True)
    counts = write_pairs(out, examples, encode, np_dtype, PROMPT, END)
    with open(os.path.join(out, "meta.pkl"), "wb") as f:
        pickle.dump(dict(vocab, pairs={"prompt": PROMPT, "end": END}), f)

    folder, prefix, n = COLLECTIONS[collection]
    sources = [os.path.join(cache_dir, COMMIT[:7], f"{prefix}.{i * 1000}.json") for i in range(n)]
    fp = {"source": _sha256(b"".join(open(f, "rb").read() for f in sources if os.path.exists(f))),
          "vocab": _sha256("\n".join(vocab["itos"][i] for i in range(vocab["vocab_size"])).encode("utf-8"))}
    for split in ("train", "val"):
        fp[f"pairs_{split}.bin"] = _sha256(open(os.path.join(out, f"pairs_{split}.bin"), "rb").read())
        fp[f"pairs_{split}.idx"] = _sha256(np.load(os.path.join(out, f"pairs_{split}.idx.npy")).astype("<i8").tobytes())
    unk = sum(c not in stoi for _, up, down in rows for c in up + down)
    stats = {
        "source": f"chinese-poetry@{COMMIT[:7]} {collection} regulated verse, couplets 2 and 3",
        "couplets": len(rows), "couplets_train": counts["train"], "couplets_val": counts["val"],
        "five_char": sum(len(up) == 5 for _, up, _ in rows), "seven_char": sum(len(up) == 7 for _, up, _ in rows),
        "unk_chars": unk, "vocab_from": meta, "pairs_prompt": PROMPT, "pairs_end": END,
        "val_percent": val_percent, "fingerprint": fp,
    }
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "fingerprint"}, ensure_ascii=False, indent=2))
    if expected and not _check(fp, expected, expect):
        raise SystemExit(1)
    return stats
