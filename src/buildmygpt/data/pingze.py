"""平仄：每個字是平聲還是仄聲，依《平水韻》（106 韻，1229 年刊行，公有領域）。

  buildmygpt pingze 春風送暖入千門            # 看每個字的平仄：平平仄仄仄平平
  buildmygpt complete runs/tang_couplet_mac --text 春風送暖入千門 --match-input --pingze

來源：維基文庫〈平水韻〉固定在某個版本（REVID）下載，內容的 sha256 對得上才用，跟 chinese-poetry 一樣可重現。
上平聲、下平聲的字是「平」；上聲、去聲、入聲的字是「仄」。同一個字出現在平、仄兩邊（看、思、重、為……
多音字）記為「兩」：當平當仄都可以。不在表裡的字是 None（不知道）。
用今天的普通話聲調判斷會錯在入聲字：國、白、石、竹、一，現在念一、二聲，在詩裡卻是仄聲。

對聯的平仄規則（律詩的對仗句也一樣）：
- 「一三五不論，二四六分明」：每一句（標點隔開的一段）的第 2、4、6 個字，上下聯平仄相反；句尾也相反
- 上聯以仄聲收尾、下聯以平聲收尾（仄起平收）
第 1、3、5 個字（句尾除外）不限制。
"""
import hashlib
import json
import os
import re

REVID = 8264804   # zh.wikisource.org〈平水韻〉2026-08-12 的版本
SHA256 = "c0003fa238f6cb2c767f7747fae33eecde8c06da3eb661ab9d48bbff655857d9"
API = ("https://zh.wikisource.org/w/api.php?action=query&prop=revisions&revids={revid}"
       "&rvprop=ids|content&rvslots=main&format=json&formatversion=2")
RE_HAN = re.compile(r"[㐀-鿿豈-﫿]")
PING, ZE, BOTH = "平", "仄", "兩"
_TABLE = None


def _fetch(cache_dir):
    path = os.path.join(cache_dir, f"pingshui_{REVID}.txt")
    if not os.path.exists(path):
        import requests

        r = requests.get(API.format(revid=REVID), timeout=60,
                         headers={"User-Agent": "buildMyGPT (https://github.com/changyy/py-buildMyGPT)"})
        r.raise_for_status()
        text = r.json()["query"]["pages"][0]["revisions"][0]["slots"]["main"]["content"]
        os.makedirs(cache_dir, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    text = open(path, encoding="utf-8").read()
    got = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if got != SHA256:
        raise SystemExit(f"{path}: sha256 {got} != expected {SHA256} — delete it and download again")
    return text


def parse(text):
    """〈平水韻〉的 wikitext → {字: 平 | 仄 | 兩}。"""
    table, tone = {}, None
    for line in text.splitlines():
        head = re.fullmatch(r"==(.+?)==", line.strip())
        if head:
            tone = PING if "平聲" in head.group(1) else ZE
            continue
        if tone is None or "{{" in line or "[[" in line:   # 韻目那一行（上平聲一{{++|東}}）、模板、分類
            continue
        for ch in RE_HAN.findall(line.replace("【詞】", "").replace("【辭】", "")):
            old = table.get(ch)
            table[ch] = tone if old in (None, tone) else BOTH
    return table


def table(cache_dir="data/_cache/pingshui"):
    global _TABLE
    if _TABLE is None:
        _TABLE = parse(_fetch(cache_dir))
    return _TABLE


def tones(text, tbl=None):
    """每個字的平仄；標點原樣保留，不認得的字是「？」。"""
    tbl = tbl if tbl is not None else table()
    return "".join(tbl.get(c, "？") if RE_HAN.match(c) else c for c in text)


def clauses(text):
    """[(起點, 終點)]：被標點隔開的每一句在 text 裡的位置。"""
    return [(m.start(), m.end()) for m in re.finditer(r"[㐀-鿿豈-﫿]+", text)]


def rule(up, tbl=None):
    """上聯 → 下聯每個位置要求的平仄 {位置: 平 | 仄}（位置 = 字在上聯 / 下聯裡的 index，兩邊格式一樣）。

    每句第 2、4、6… 個字和句尾跟上聯相反；上聯那個字是「兩」或不認得就不限制。
    最後一個字固定是平（仄起平收），不管上聯怎麼收。"""
    tbl = tbl if tbl is not None else table()
    need = {}
    for s, e in clauses(up):
        for k in range(s, e):
            if (k - s) % 2 == 1 or k == e - 1:
                t = tbl.get(up[k])
                if t in (PING, ZE):
                    need[k] = ZE if t == PING else PING
    spans = clauses(up)
    if spans:
        need[spans[-1][1] - 1] = PING
    return need


def fits(ch, want, tbl=None):
    tbl = tbl if tbl is not None else table()
    t = tbl.get(ch)
    return t == want or t == BOTH


def score(up, down, tbl=None):
    """(符合的位置數, 有要求的位置數)：下聯跟上聯的平仄規則對得上幾個位置。"""
    tbl = tbl if tbl is not None else table()
    need = rule(up, tbl)
    ok = sum(1 for k, want in need.items() if k < len(down) and fits(down[k], want, tbl))
    return ok, len(need)


def stats(tbl):
    return {"chars": len(tbl), "ping": sum(v == PING for v in tbl.values()), "ze": sum(v == ZE for v in tbl.values()),
            "both": sum(v == BOTH for v in tbl.values()), "source": f"zh.wikisource 平水韻 revid {REVID}"}


if __name__ == "__main__":
    print(json.dumps(stats(table()), ensure_ascii=False))
