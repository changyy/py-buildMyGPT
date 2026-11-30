"""任務微調（SFT）：把「輸入 → 輸出」配對變成訓練 batch，以及用模型完成一筆任務。

訓練時一筆資料長這樣（以全唐詩為例）：

    秦川雄帝宅，函谷壯皇居。…\\n題：帝京篇十首 一\\n
    └──────── input ────────┘└prompt┘└── output ──┘└end┘

x / y 跟一般語言模型一樣錯開一格，但 y 只有 output + end 的位置有答案，其他設成 -1
（cross_entropy 的 ignore_index），所以 loss 只算「標題寫得好不好」，不要求模型背內文。
"""


def pairs_batch(toks, idx, rows, T):
    """回傳 numpy (x, y)，shape (len(rows), T)。輸入太長時保留開頭、截掉後面，prompt 與 output 一定保留。"""
    import numpy as np

    x = np.zeros((len(rows), T), dtype=np.int64)
    y = np.full((len(rows), T), -1, dtype=np.int64)
    for b, r in enumerate(rows):
        s, ps, os_, e = (int(v) for v in idx[r])
        prompt, output = toks[ps:os_], toks[os_:e][: T]          # output 超過 T 的極端情況直接截斷
        room = max(T + 1 - len(prompt) - len(output), 0)
        seq = np.concatenate([toks[s:min(ps, s + room)], prompt, output]).astype(np.int64)[: T + 1]
        out_start = len(seq) - len(output)
        n = len(seq) - 1
        x[b, :n] = seq[:-1]
        y[b, :n] = seq[1:]
        y[b, : max(out_start - 1, 0)] = -1                      # 只有預測 output 的位置算 loss
    return x, y


def complete(model, encode, decode, text, prompt, end, max_new_tokens=48, temperature=0.0, top_k=None, device="cpu",
             prefix=""):
    """給一段輸入，接上 prompt，生成到 end 為止。temperature=0 為 greedy（每次取機率最高的字）。
    prefix：輸出的開頭先替模型寫好（例如「意象：」），模型從那裡接著寫；回傳的輸出包含 prefix。"""
    import torch

    T = model.config.block_size
    p_ids, end_ids = encode(prompt), encode(end)
    room = max(T - len(p_ids) - 8, 1)                            # 預留一點空間給輸出開頭
    ids = encode(text)[:max(room - len(prefix), 1)] + p_ids + (encode(prefix) if prefix else [])
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
    stop = end_ids[0] if len(end_ids) == 1 else None
    seq = end_ids if len(end_ids) > 1 else None                  # 多字元結尾（例如輸出本身有換行時用 "\n\n"）
    y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, stop_token=stop, stop_seq=seq)
    out = prefix + decode(y[0, len(ids):].tolist())
    return out.split(end)[0] if end else out
