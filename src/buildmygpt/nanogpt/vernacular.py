"""白話文 → 詩：把一段白話當成搜尋的 query，先理解、再擴展、再檢索，最後交給 compose 寫詩、排序。

  buildmygpt compose runs/<run> --text "好想家，窗外一直下雨，一個人點著燈睡不著" --form 五言絕句 -n 40

模型只學過「詩題 → 詩」，看不懂白話；所以不重新訓練，而是在前面加一段「query understanding」：
1. 擴展（query expansion）：白話詞對照文言詞（想家 → 故園、思歸；下雨 → 雨、夜雨），對照表在 MODERN
2. 字面詞：白話裡本來就是詩語的詞（例如「明月」「春風」），在語料裡出現夠多次就保留
3. 意象：從 1、2 挑出語料裡確實常見的詞，當 compose 的 imagery（排序時檢查有沒有扣題）
4. 詩題：用這些詞在全唐詩裡做 BM25 檢索，拿最相關的幾首詩的詩題；再加一個由兩個意象拼成的新詩題
5. 每個詩題各寫幾首候選，全部放在一起，用 compose 的同一套分數排序
這是「快路線」：不需要成對資料。之後用「白話 → 詩」成對資料微調的模型，要贏過這條基準線才算數。
"""
import math
import os
import re

from .compose import FORMS, RE_CLAUSE, generate, load_model, rank

# 白話 → 文言（全唐詩裡常見的寫法）。長的詞先比對，比對到的部分不再拆字。
MODERN = {
    "想家": ["思歸", "故園", "故鄉"], "思鄉": ["思歸", "故園", "故鄉"], "家鄉": ["故鄉", "故園"], "故鄉": ["故鄉", "故園"],
    "回家": ["歸", "歸來"], "回去": ["歸", "歸去"],
    "離開": ["離別", "別"], "分別": ["離別", "別離"], "告別": ["離別", "送別"], "再見": ["別"], "送別": ["送別", "送君"],
    "朋友": ["故人", "知己"], "老朋友": ["故人"], "好朋友": ["知己", "故人"],
    "一個人": ["孤", "獨"], "孤單": ["孤", "寂寞"], "寂寞": ["寂寞", "孤"], "孤獨": ["孤", "獨"],
    "晚上": ["夜"], "夜晚": ["夜"], "半夜": ["夜半", "深夜"], "深夜": ["深夜", "夜半"],
    "早上": ["曉", "清晨"], "清晨": ["清晨", "曉"], "早晨": ["曉", "清晨"],
    "傍晚": ["黃昏", "日暮"], "黃昏": ["黃昏", "夕陽"], "夕陽": ["夕陽", "斜陽"],
    "下雨": ["雨", "夜雨", "風雨"], "雨天": ["雨", "風雨"], "下雪": ["雪", "風雪"],
    "月亮": ["明月", "月"], "太陽": ["白日", "日"], "星星": ["星"],
    "燈光": ["孤燈", "燈"], "檯燈": ["孤燈", "燈"], "點燈": ["孤燈", "燈"],
    "窗外": ["窗"], "窗戶": ["窗"],
    "喝酒": ["酒", "醉"], "喝醉": ["醉"], "酒": ["酒"],
    "睡不著": ["不眠", "無眠", "夢"], "失眠": ["不眠", "無眠"], "做夢": ["夢"],
    "難過": ["愁", "淚"], "傷心": ["愁", "斷腸", "淚"], "悲傷": ["悲", "愁"], "哭": ["淚"], "眼淚": ["淚"],
    "開心": ["歡", "笑"], "快樂": ["歡", "樂"], "高興": ["喜", "歡"],
    "擔心": ["憂", "愁"], "煩惱": ["愁", "憂"], "憂愁": ["憂", "愁"],
    "思念": ["相思", "憶"], "想念": ["相思", "憶"], "想你": ["相思", "憶君"], "懷念": ["憶", "懷"], "想起": ["憶"],
    "喜歡你": ["相思"], "愛情": ["相思", "情"], "情人": ["相思", "佳人"],
    "變老": ["白髮", "老"], "老了": ["白髮", "老"], "白頭髮": ["白髮"], "年紀": ["老", "白髮"],
    "時間": ["光陰", "歲月"], "時光": ["光陰", "流年"], "歲月": ["歲月", "流年"],
    "春天": ["春", "春風"], "夏天": ["夏", "炎"], "秋天": ["秋", "秋風"], "冬天": ["冬", "寒"],
    "很冷": ["寒"], "寒冷": ["寒"], "冷": ["寒"],
    "花開": ["花開", "花"], "花謝": ["落花"], "落花": ["落花"], "葉子": ["葉", "落葉"], "落葉": ["落葉"],
    "爬山": ["登高", "山"], "登山": ["登高", "山"], "山上": ["山"],
    "大海": ["滄海", "海"], "海邊": ["海"], "河流": ["流水", "江"], "河邊": ["江", "流水"], "江邊": ["江"],
    "湖邊": ["湖"], "小船": ["孤舟", "舟"], "坐船": ["舟"], "船": ["舟"],
    "旅行": ["客", "行路"], "出遠門": ["客", "遠行"], "遠方": ["天涯", "遠"], "異鄉": ["他鄉", "客"], "外地": ["他鄉", "客"],
    "城市": ["城"], "戰爭": ["征戰", "沙場"], "打仗": ["征戰", "沙場"], "士兵": ["征人", "戍"], "邊疆": ["邊", "塞"],
    "寺廟": ["寺", "僧"], "和尚": ["僧"], "鐘聲": ["鐘"],
    "彈琴": ["琴"], "音樂": ["琴", "曲"], "笛子": ["笛"], "歌聲": ["歌"],
    "柳樹": ["柳"], "桃花": ["桃花"], "梅花": ["梅"], "竹子": ["竹"], "草地": ["芳草", "草"], "小草": ["草"],
    "白雲": ["白雲", "雲"], "雲": ["雲"], "霧": ["煙", "霧"],
    "安靜": ["靜", "空"], "寧靜": ["靜"],
    "媽媽": ["慈母", "母"], "母親": ["慈母", "母"], "爸爸": ["父"], "家人": ["親", "家"], "兄弟": ["兄弟"], "孩子": ["兒"],
    "寫信": ["書", "寄"], "家書": ["家書"], "寄信": ["寄", "書"],
    "等待": ["待", "望"], "等你": ["待君", "望"], "遠望": ["望"], "看著": ["望"],
    "以前": ["舊", "往事"], "過去": ["往事", "舊"], "回憶": ["憶", "往事"], "今年": ["今年"], "明天": ["明朝"],
    "鳥": ["鳥"], "候鳥": ["雁"], "大雁": ["雁", "歸雁"],
}
# 表達心情的白話詞：拼新詩題時放在後面（景在前、情在後，像「夜雨思歸」）
FEELINGS = {"想家", "思鄉", "回家", "回去", "離開", "分別", "告別", "再見", "送別", "一個人", "孤單", "寂寞", "孤獨",
            "睡不著", "失眠", "難過", "傷心", "悲傷", "開心", "快樂", "高興", "擔心", "煩惱", "憂愁", "思念", "想念",
            "想你", "懷念", "想起", "喜歡你", "愛情", "變老", "老了", "等待", "等你", "回憶"}
# 白話裡出現時直接當意象的字（自然景物、時間、器物）
IMAGERY_CHARS = set("月雨風花山水雪雲夜秋春冬燈酒柳雁江舟煙霜露星松竹梅菊鐘笛琴橋城樓窗草葉鶯蟬鶴鴻潮波湖海泉溪")
# 不當字面詞的字：白話的虛詞、代名詞
STOP_CHARS = set("的了著是我你他她它們這那嗎呢吧啊呀很都也就要會在有沒不和跟與及或而且但所以因為如果把被讓給對到得地")
RE_CJK_RUN = re.compile(r"[㐀-鿿豈-﫿]+")


def analyse(text, corpus_text, min_count=5):
    """白話 → terms：[(term, weight, source)]，依權重排序。只留語料裡出現至少 min_count 次的詞。"""
    terms = {}

    def add(term, w, src):
        if term not in terms or terms[term][0] < w:
            terms[term] = (w, src)

    covered = set()
    for key in sorted(MODERN, key=len, reverse=True):
        for m in re.finditer(re.escape(key), text):
            if any(i in covered for i in range(m.start(), m.end())):
                continue
            covered.update(range(m.start(), m.end()))
            for rank_, t in enumerate(MODERN[key]):
                add(t, 2.0 - 0.2 * rank_, f"{key}→{t}")
    for m in RE_CJK_RUN.finditer(text):
        run, base = m.group(0), m.start()
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if base + i in covered or base + i + 1 in covered or set(bg) & STOP_CHARS:
                continue
            add(bg, 1.0, f"「{bg}」")
        for i, ch in enumerate(run):
            if base + i not in covered and ch in IMAGERY_CHARS:
                add(ch, 0.8, f"「{ch}」")
    out = []
    for t, (w, src) in terms.items():
        n = corpus_text.count(t)
        if n >= min_count:
            out.append((t, w, src, n))
    return sorted(out, key=lambda r: (-r[1], -len(r[0]), -r[3]))


def _source(src):
    return src.split("→")[0] if "→" in src else src


def pick_imagery(terms, k=3):
    """意象：每個白話詞先各挑一個（多字、權重高的優先），不夠再補；跟已選的詞重疊（子字串）就跳過，
    避免「想家」一個詞就佔掉三個名額，或「雨」「夜雨」同時入選。"""
    ordered = sorted(terms, key=lambda r: (-(r[1] + 0.3 * (len(r[0]) > 1)), -r[3]))
    chosen, used = [], set()
    for first_pass in (True, False):
        for t, w, src, _ in ordered:
            if len(chosen) == k:
                return chosen
            if (first_pass and _source(src) in used) or any(t in c or c in t for c in chosen):
                continue
            chosen.append(t)
            used.add(_source(src))
    return chosen


def split_poems(corpus_text):
    """語料（每首「詩題\\n內文\\n\\n」）→ [(title, body)]。"""
    poems = []
    for block in corpus_text.split("\n\n"):
        head, _, body = block.strip("\n").partition("\n")
        if head and body:
            poems.append((head.strip(), body))
    return poems


def search_titles(terms, poems, k=3, k1=1.2, b=0.75, title_boost=3.0, max_title_chars=8):
    """BM25：每首詩是一份文件（詩題的命中次數 × title_boost），回傳 [(title, score)]，詩題不重複。"""
    if not terms or not poems:
        return []
    n = len(poems)
    lengths = [len(t) + len(bd) for t, bd in poems]
    avg = sum(lengths) / n
    scores = [0.0] * n
    for t, w, *_ in terms:
        hits = [(i, title.count(t) * title_boost + body.count(t)) for i, (title, body) in enumerate(poems)
                if t in title or t in body]
        if not hits:
            continue
        idf = math.log(1 + (n - len(hits) + 0.5) / (len(hits) + 0.5))
        for i, tf in hits:
            scores[i] += w * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / avg))
    out, seen = [], set()
    for i in sorted(range(n), key=lambda i: -scores[i]):
        title = poems[i][0]
        if scores[i] <= 0 or len(out) == k:
            break
        if title in seen or not 2 <= len(title) <= max_title_chars or RE_CLAUSE.search(title) or " " in title:  # 「明月堂 二」這類組詩的子題
            continue
        seen.add(title)
        out.append((title, round(scores[i], 2)))
    return out


def synth_title(terms):
    """新詩題 = 景（雙字）+ 情（雙字），例如 夜雨 + 思歸 → 夜雨思歸；兩個詞要來自不同的白話詞、不共用字。"""
    two = [(t, _source(src)) for t, w, src, _ in terms if len(t) == 2 and "→" in src]
    scenes = [x for x in two if x[1] not in FEELINGS]
    feelings = [x for x in two if x[1] in FEELINGS]
    for pool in ((scenes, feelings), (two, two)):
        for a, ka in pool[0]:
            for c, kc in pool[1]:
                if ka != kc and a != c and not set(a) & set(c):
                    return a + c
    return None


def load_corpus_text(data_dir, decode, np_dtype):
    import numpy as np

    parts = []
    for split in ("train", "val"):
        path = os.path.join(data_dir, f"{split}.bin")
        if os.path.exists(path):
            parts.append(decode(np.fromfile(path, dtype=np_dtype).tolist()))
    return "".join(parts)


def compose_from_text(run_dir, text, form="any", n=40, titles=3, imagery=None, title=None, temperature=0.8,
                      top_k=50, seed=1, device=None, data_dir=None, strict=False, rep_penalty=1.0):
    """回傳 (rows, query)：rows 跟 compose 一樣，另外多一個 "title"；query 記錄理解出來的詞、意象、詩題。"""
    if form not in FORMS:
        raise SystemExit(f"unknown form {form!r}; choose from {', '.join(FORMS)}")
    model, encode, decode, np_dtype, data_dir, device = load_model(run_dir, device, data_dir)
    corpus = load_corpus_text(data_dir, decode, np_dtype)
    if not corpus:
        raise SystemExit(f"--text needs the corpus ({data_dir}/train.bin) to find imagery and titles — run buildmygpt prepare")
    terms = analyse(text, corpus)
    if not terms and not (title and imagery):
        raise SystemExit("found no poetic words in the text — add a few concrete images (月、雨、山…) or pass --title / --imagery")
    imagery = imagery or pick_imagery(terms)
    found = search_titles(terms, split_poems(corpus), k=titles)
    title_list = [title] if title else []
    synth = synth_title(terms)
    if synth and synth not in title_list:
        title_list.append(synth)
    title_list += [t for t, _ in found if t not in title_list]
    title_list = title_list[:max(1, titles)]

    per = max(1, math.ceil(n / len(title_list)))
    cands, losses, owners = [], [], []
    for i, t in enumerate(title_list):
        c, l = generate(model, encode, decode, t, form, per, temperature, top_k, seed + i, "", device,
                        strict=strict, rep_penalty=rep_penalty)
        cands += c
        losses += l
        owners += [t] * len(c)
    index = {c for c in RE_CLAUSE.split(corpus) if len(c) >= 4} or None
    rows = rank(cands, form=form, imagery=imagery, index=index, losses=losses)
    for r in rows:
        r["title"] = owners[r["i"]]
    query = {"terms": [(t, round(w, 2), src, cnt) for t, w, src, cnt in terms], "imagery": imagery,
             "titles": title_list, "retrieved": found, "synthesized": synth}
    return rows, query


def print_query(query):
    print("query understanding")
    shown = ", ".join(f"{src}" for _, _, src, _ in query["terms"][:12])
    print(f"  terms     {shown or '-'}")
    print(f"  imagery   {', '.join(query['imagery']) or '-'}")
    found = ", ".join(f"{t} ({s})" for t, s in query["retrieved"]) or "-"
    print(f"  BM25      {found}")
    if query["synthesized"]:
        print(f"  new title {query['synthesized']}")
    print(f"  titles    {', '.join(query['titles'])}\n")


def print_ranked(rows, top=3):
    fmt = lambda v: " -  " if v is None else f"{v:.2f}"  # noqa: E731
    print(f"{len(rows)} candidates, ranked (score = weighted form / imagery / originality / fluency − repetition)")
    print(f"{'#':>2} {'score':>6} {'form':>5} {'img':>5} {'orig':>5} {'flu':>5} {'rep':>5}  {'title':<8} first line")
    for i, r in enumerate(rows, 1):
        first = r["poem"].split("\n")[0][:24]
        print(f"{i:>2} {r['score']:>6.2f} {fmt(r['form']):>5} {fmt(r['imagery']):>5} {fmt(r['originality']):>5} "
              f"{fmt(r['fluency']):>5} {r['penalty']:>5.2f}  {r['title']:<8} {first}")
    for i, r in enumerate(rows[:top], 1):
        print(f"\n#{i}  {r['title']}\n{r['poem']}")
