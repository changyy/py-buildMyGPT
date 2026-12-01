"""格式限制解碼（constrained decoding）：生成的時候就保證格式，不靠事後篩選。

每一步先依「目前寫到格式的哪個位置」決定哪些字可以選，其他字的分數設成 -inf，再照常 temperature / top_k 抽樣：
- 詩題（可選）：只能是漢字，至少 1 字、最多 MAX_TITLE 字，然後換行
- 內文：五言 / 七言、絕句 / 律詩的位置固定 —— 第 5（或 7）個字之後一定是「，」，句尾一定是「。？！」，
  每聯之間換行；其他位置只能是漢字（不能是標點、換行、<unk>）
- 開頭的說明行（可選，header=N）：詩題之前先寫 N 行不限內容的文字，例如「意象：月、故鄉」，每行最多 MAX_HEADER 個字
- 自訂格式（pattern）：例如對聯的下聯 = 上聯的「形狀」：漢字的位置一樣、標點一樣（match_pattern(上聯)）
- 每個位置可用的字（allow={位置: 字的集合}）：例如對聯的平仄，第 2 個字只能是仄聲字（data/pingze.py）
另外有重複懲罰（rep_penalty > 1：內文已經出現過的字，分數往下壓）與「同一個字不能連續三次」。

模型本來就學過格式，限制只是把偶爾的出錯（六個字一句、「隆隆隆」）擋掉；寫得好不好還是模型決定。
"""
import re

from .compose import FORMS

MAX_TITLE = 12
MAX_HEADER = 40
END_CHARS = "。？！"
RE_HAN = re.compile(r"^[㐀-鿿豈-﫿]$")


def body_pattern(form):
    size, count = FORMS[form]
    if size is None or count is None:
        raise SystemExit(f"constrained decoding needs a fixed form (五言絕句、七言絕句、五言律詩、七言律詩), got {form!r}")
    line = "?" * size + "，" + "?" * size + "。"
    return "\n".join([line] * (count // 2))


def match_pattern(text):
    """上聯 → 下聯的格式：每個漢字換成 ?，標點照抄（「春風送暖，」→「????，」）。"""
    return "".join("?" if RE_HAN.match(c) else c for c in text.strip())


def split_header(text, header):
    """去掉開頭 header 行 → (說明行還沒寫完時的目前這一行, None) 或 (None, 其餘文字)。"""
    if header <= 0:
        return None, text
    parts = text.split("\n", header)
    if len(parts) <= header:
        return parts[-1], None
    return None, parts[header]


def slot(text, pattern, title, header=0):
    """text = 目前已生成的部分 → ("any" | "any_or_nl" | "han" | "han_or_nl" | "chars" | "done", chars)。"""
    line, text = split_header(text, header)
    if text is None:
        if not line:
            return "any", None
        return ("chars", "\n") if len(line) >= MAX_HEADER else ("any_or_nl", None)
    if title:
        if "\n" not in text:
            if not text:
                return "han", None
            return ("chars", "\n") if len(text) >= MAX_TITLE else ("han_or_nl", None)
        text = text.split("\n", 1)[1]
    i = len(text)
    if i >= len(pattern):
        return "done", None
    p = pattern[i]
    if p == "?":
        return "han", None
    return "chars", (END_CHARS if p == "。" else p)


def generate(model, idx, max_new_tokens, stoi, itos, form, title=True, temperature=0.8, top_k=50,
             rep_penalty=1.0, start="", header=0, pattern=None, avoid="", allow=None):
    """idx: (B, T) 的開頭（輸入 + prompt）。回傳每一筆生成的文字（[說明行\\n]詩題\\n內文，或只有內文）。"""
    import torch

    pattern = pattern or body_pattern(form)   # avoid：內文不能出現的字（例如下聯不重複上聯的字）
    V = model.config.vocab_size
    device = idx.device
    han = torch.zeros(V, dtype=torch.bool)
    for i in range(V):
        ch = itos[i]
        if isinstance(ch, str) and RE_HAN.match(ch):
            han[i] = True
    han = han.to(device)
    nl = stoi.get("\n")
    texts = [start] * idx.size(0)
    budget = max(max_new_tokens, len(pattern) + (MAX_TITLE + 1 if title else 0) + header * (MAX_HEADER + 1))
    unk = stoi.get("<unk>")
    allowed = {}   # 內文第 k 個位置 → 可用字的 mask
    for k, chars in (allow or {}).items():
        m = torch.zeros(V, dtype=torch.bool)
        for ch in chars:
            j = stoi.get(ch)
            if j is not None:
                m[j] = True
        allowed[k] = m.to(device)
    with torch.no_grad():
        for _ in range(budget):
            kinds = [slot(t, pattern, title, header) for t in texts]
            if all(k == "done" for k, _ in kinds):
                break
            cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size:]
            logits, _ = model(cond)
            logits = logits[:, -1, :].float()
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for b, (kind, chars) in enumerate(kinds):
                if kind == "done":
                    if nl is not None:
                        mask[b, nl] = True        # 寫完了：只填換行，等其他筆寫完
                    continue
                rest = split_header(texts[b], header)[1]
                if kind in ("any", "any_or_nl"):
                    mask[b] = True
                    if unk is not None:
                        mask[b, unk] = False
                    if kind == "any" and nl is not None:
                        mask[b, nl] = False
                elif kind in ("han", "han_or_nl"):
                    mask[b] = han
                    if kind == "han_or_nl" and nl is not None:
                        mask[b, nl] = True
                    if title and "\n" not in rest and rest and rest[-1] in stoi:
                        mask[b, stoi[texts[b][-1]]] = False   # 詩題裡不重複同一個字（臺隍隍廟）
                else:
                    for ch in chars:
                        if ch in stoi:
                            mask[b, stoi[ch]] = True
                if kind == "han":
                    for ch in avoid:
                        if ch in stoi and han[stoi[ch]]:
                            mask[b, stoi[ch]] = False
                    body = rest.split("\n", 1)[1] if title and "\n" in rest else rest
                    if len(body) in allowed:
                        m = mask[b] & allowed[len(body)]
                        if m.any():                       # 全被擋掉（例如可用的字都在 avoid 裡）就不限制這一格
                            mask[b] = m
                    if len(body) >= 2 and body[-1] == body[-2] and body[-1] in stoi:
                        mask[b, stoi[body[-1]]] = False   # 不能連續三個同樣的字
                    if rep_penalty != 1.0:
                        for ch in set(body):
                            j = stoi.get(ch)
                            if j is not None and han[j]:
                                v = logits[b, j]
                                logits[b, j] = v / rep_penalty if v > 0 else v * rep_penalty
                if not mask[b].any():                     # 詞典裡沒有需要的標點：放寬成不限制
                    mask[b] = True
            logits = logits.masked_fill(~mask, float("-inf"))
            if temperature == 0:
                nxt = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            idx = torch.cat((idx, nxt), dim=1)
            for b, (kind, _) in enumerate(kinds):
                if kind != "done":
                    texts[b] += itos[int(nxt[b])]
    return [t[len(start):] if start else t for t in texts]
