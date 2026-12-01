"""中文詩語料：chinese-poetry（https://github.com/chinese-poetry/chinese-poetry，MIT）。

  buildmygpt prepare poetry                                   # 全唐詩 → data/tang
  buildmygpt prepare poetry --collection song --author 蘇軾   # 蘇軾的宋詩 → data/song_蘇軾
  buildmygpt prepare poetry --collection tang+song            # 唐詩 + 宋詩 → data/tang_song（約 30 萬首）

固定在某個 commit 下載，每個人拿到的是同一份資料，實驗數字才能重現。資料本身不進 git，需要時重新算出來：
stats.json 的 fingerprint 記錄來源與每個產出檔的 sha256；預設的全唐詩會自動跟 REFERENCE 比對，
其他組合可用 --expect <舊的 stats.json> 驗證重建結果一字不差。產出兩種資料、共用同一份詞典：
- 語言模型語料 train.bin / val.bin：每首詩寫成「詩題\\n內文\\n\\n」，像一篇有標題的文章
- 任務配對 pairs_*.bin：內文 → 詩題（見 data/pairs.py），用來微調「給內容、寫標題」
train / val 以「首」為單位、依 id 的 md5 切分，兩種資料的切分一致：val 的詩，預訓練時也沒看過。
"""
import collections
import hashlib
import json
import os
import pickle

from .pairs import hash_split, write_pairs

COMMIT = "b8594f81a89752241442f2ce267d6f66f96704ee"  # 2026-06-17
RAW = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/{commit}/{path}"
COLLECTIONS = {
    # name: (目錄, 檔名前綴, 檔案數；每檔 1000 首)
    "tang": ("全唐诗", "poet.tang", 58),
    "song": ("全唐诗", "poet.song", 255),
}
PROMPT = "\n題："
END = "\n"
COUPLET_PROMPT = "\n下聯："   # prepare couplets 用；詞典先保留這幾個字，小的子集（單一作者）也能接著做對聯
MAX_TITLE_CHARS = 30
# 預設參數（全唐詩、不篩作者、val 5%、min_freq 1）在 COMMIT 上的參考指紋：重建出來不一樣就代表資料或程式變了
REFERENCE = {
    ("tang", None, 5.0, 1): {
        "source": "3f7d2ecd229e8f4cca51255f6cc584509e2ad481f7c13cab8b02e1c656a065a0",
        "vocab": "4a2f7f480ee258b32f79a1c56be7e591f05b39eb31c6f7628663615fd7001ae4",
        "train.bin": "6801df0e37b52b5bd20f5f1938a4ccf6367bbfcdc45e946f165e36fceb206acd",
        "val.bin": "0ebaf96a1713881b7972f62a27d316b578170a886f322a362deb02a4a359ecc3",
        "pairs_train.bin": "edfbf7147d3239508059a7882c38d36d8b53f57f441e4ab32e745efc899d8e02",
        "pairs_val.bin": "c7ac3cf65f8ec00b441088fec60dc9d627a8176dbd889ce88ec3acd07606e177",
        "pairs_train.idx": "0e279d0327a62f5fc2e429f6978febf4e8ad3df77b0432dbecde7ed4fe0f48bd",
        "pairs_val.idx": "c8e3e6af0014019e7b037559a5c8bfe7807f59dbaf8522b5e72ea6b27223f41b",
    },
}


def parts(collection):
    """"tang+song" → ["tang", "song"]：多個集合合併成一份語料。"""
    names = collection.split("+")
    bad = [c for c in names if c not in COLLECTIONS]
    if bad or len(set(names)) != len(names):
        raise SystemExit(f"unknown or repeated collection in {collection!r}; choose from {sorted(COLLECTIONS)} joined by '+'")
    return names


def source_files(collection, cache_dir="data/_cache/chinese-poetry"):
    """這個集合（可用 + 合併）在 cache 裡的來源 JSON 路徑，算指紋用。"""
    return [os.path.join(cache_dir, COMMIT[:7], f"{COLLECTIONS[c][1]}.{i * 1000}.json")
            for c in parts(collection) for i in range(COLLECTIONS[c][2])]


def _download(collection, cache_dir):
    files = []
    for c in parts(collection):
        files += _download_one(c, cache_dir)
    return files


def _download_one(collection, cache_dir):
    import requests

    folder, prefix, n = COLLECTIONS[collection]
    os.makedirs(cache_dir, exist_ok=True)
    files = []
    for i in range(n):
        name = f"{prefix}.{i * 1000}.json"
        path = os.path.join(cache_dir, name)
        if not os.path.exists(path):
            url = RAW.format(commit=COMMIT, path=f"{folder}/{name}")
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            with open(path + ".tmp", "wb") as f:
                f.write(r.content)
            os.replace(path + ".tmp", path)
            print(f"  downloaded {name}")
        files.append(path)
    return files


def load_poems(collection="tang", author=None, cache_dir="data/_cache/chinese-poetry"):
    poems = []
    for path in _download(collection, os.path.join(cache_dir, COMMIT[:7])):
        for p in json.load(open(path, encoding="utf-8")):
            if author and p.get("author") != author:
                continue
            title = (p.get("title") or "").strip()
            body = "\n".join(s.strip() for s in p.get("paragraphs", []) if s.strip())
            if title and body and len(title) <= MAX_TITLE_CHARS:
                poems.append({"id": p.get("id") or title + body[:20], "author": p.get("author", ""),
                              "title": title, "body": body})
    return poems


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(out, source_files, chars):
    """資料指紋：來源 JSON、各產出檔的內容、詞典。用內容算，不受檔案格式版本影響。"""
    import numpy as np

    fp = {"source": _sha256(b"".join(open(f, "rb").read() for f in source_files)),
          "vocab": _sha256("\n".join(chars).encode("utf-8"))}
    for name in ("train.bin", "val.bin", "pairs_train.bin", "pairs_val.bin"):
        fp[name] = _sha256(open(os.path.join(out, name), "rb").read())
    for split in ("train", "val"):
        fp[f"pairs_{split}.idx"] = _sha256(np.load(os.path.join(out, f"pairs_{split}.idx.npy")).astype("<i8").tobytes())
    return fp


def _check(fp, expected, label):
    bad = sorted(k for k in expected if fp.get(k) != expected[k])
    if bad:
        print(f"FINGERPRINT MISMATCH vs {label}: {', '.join(bad)} — the data differs from the reference; numbers will not be comparable")
        return False
    print(f"fingerprint OK: identical to {label}")
    return True


def prepare(out=None, collection="tang", author=None, val_percent=5.0, min_freq=1, cache_dir="data/_cache/chinese-poetry",
            expect=None, keep_cache=True):
    import numpy as np

    out = out or os.path.join("data", collection.replace("+", "_") + (f"_{author}" if author else ""))
    expected = None
    if expect:  # 先讀：expect 常常就是 out 裡即將被覆寫的 stats.json
        expected = json.load(open(expect, encoding="utf-8")).get("fingerprint")
        if not expected:
            raise SystemExit(f"{expect} has no fingerprint to compare with")
    poems = load_poems(collection, author, cache_dir)
    if not poems:
        raise SystemExit(f"no poems found for collection={collection} author={author}")
    for p in poems:
        p["split"] = hash_split(p["id"], val_percent)
    docs = {s: "".join(f"{p['title']}\n{p['body']}\n\n" for p in poems if p["split"] == s) for s in ("train", "val")}

    # 字元級詞典：只看 train（避免偷看 val），再補上 prompt 用到的字；罕見字併成 <unk>（id 0）
    cnt = collections.Counter(docs["train"])
    chars = ["<unk>"] + sorted({c for c, n in cnt.items() if n >= min_freq} | set(PROMPT + END + COUPLET_PROMPT))
    stoi = {c: i for i, c in enumerate(chars)}
    encode = lambda s: [stoi.get(c, 0) for c in s]  # noqa: E731
    np_dtype = np.uint16 if len(chars) < 65536 else np.uint32

    os.makedirs(out, exist_ok=True)
    for s in ("train", "val"):
        np.array(encode(docs[s]), dtype=np_dtype).tofile(os.path.join(out, f"{s}.bin"))
    counts = write_pairs(out, ((p["split"], p["body"], p["title"]) for p in poems), encode, np_dtype, PROMPT, END)
    meta = {"vocab_size": len(chars), "stoi": stoi, "itos": dict(enumerate(chars)),
            "pairs": {"prompt": PROMPT, "end": END}}
    with open(os.path.join(out, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    val_ids = np.array(encode(docs["val"]))
    titles = [len(p["title"]) for p in poems]
    stats = {
        "source": f"chinese-poetry@{COMMIT[:7]} {collection}" + (f" author={author}" if author else ""),
        "poems": len(poems), "poems_train": counts["train"], "poems_val": counts["val"],
        "chars_train": len(docs["train"]), "chars_val": len(docs["val"]),
        "vocab_size": len(chars), "min_freq": min_freq,
        "unk_rate_val": round(float((val_ids == 0).mean()), 6) if val_ids.size else 0.0,
        "title_chars_mean": round(sum(titles) / len(titles), 2),
        "pairs_prompt": PROMPT, "pairs_end": END,
    }
    sources = source_files(collection, cache_dir)
    stats["fingerprint"] = fingerprint(out, sources, chars)
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "fingerprint"}, ensure_ascii=False, indent=2))

    ok = True
    key = (collection, author, float(val_percent), int(min_freq))
    if key in REFERENCE:
        ok = _check(stats["fingerprint"], REFERENCE[key], f"the buildMyGPT reference for {collection}@{COMMIT[:7]}")
    if expected:
        ok = _check(stats["fingerprint"], expected, expect) and ok
    if not keep_cache:  # 以時間換空間：下載的 JSON 用完就刪，下次重新下載（約 40 秒）
        for f in sources:
            if os.path.exists(f):
                os.remove(f)
        print(f"removed downloaded sources in {os.path.dirname(sources[0])}")
    if not ok:
        raise SystemExit(1)
    return stats
