"""Attention 拆解：手刻 → 對答案 → 看訓練好的模型在「檢索」什麼。

  buildmygpt attention check                     # 手刻 attention 與 PyTorch 對答案 + causal mask 洩漏測試
  buildmygpt attention show runs/xxx --text "..."  # 每個位置注意力最高的前文位置（像看檢索結果）

把 self-attention 當成 soft retrieval：
  q = 這個位置想找什麼（query）
  k = 每個前文位置的索引鍵（key）
  v = 每個前文位置被取回時提供的內容（value）
  score = q·k / sqrt(d)   → 相關度
  softmax(score)          → 權重加總為 1（不是取 top-1，而是全部加權平均）
  y = Σ 權重 × v          → 檢索結果
"""
import math
import os
import pickle


def attention_by_hand(q, k, v, causal=True):
    """單一 head 的 attention，一步一步寫出來。q, k, v: (..., T, d)"""
    import torch

    T, d = q.size(-2), q.size(-1)
    score = q @ k.transpose(-2, -1) / math.sqrt(d)            # (..., T, T) 每個 query 對每個 key 的相關度
    if causal:
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
        score = score.masked_fill(future, float("-inf"))       # 未來的位置分數設 -inf → softmax 後權重 0
    weight = torch.softmax(score, dim=-1)                       # 每一列加總 = 1
    return weight @ v, weight


def _row(label, a, b):
    diff = (a - b).abs().max().item()
    print(f"{label:<44} max |diff| = {diff:.2e}")
    return diff


def check(tol=1e-5, seed=0):
    import torch
    import torch.nn.functional as F

    from .model import CausalSelfAttention, GPTConfig

    torch.manual_seed(seed)
    B, T, C, nh = 2, 8, 32, 4
    hs = C // nh
    x = torch.randn(B, T, C, dtype=torch.float64)
    ok = True

    # 1) 單頭：手刻 vs F.scaled_dot_product_attention
    Wq, Wk, Wv = (torch.randn(C, hs, dtype=torch.float64) / math.sqrt(C) for _ in range(3))
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    y_hand, weight = attention_by_hand(q, k, v, causal=True)
    y_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ok &= _row("single head: by hand vs sdpa (causal)", y_hand, y_ref) < tol
    ok &= _row("single head: by hand vs sdpa (no mask)", attention_by_hand(q, k, v, causal=False)[0],
               F.scaled_dot_product_attention(q, k, v, is_causal=False)) < tol
    ok &= _row("softmax rows sum to 1", weight.sum(-1), torch.ones(B, T, dtype=torch.float64)) < tol

    # 2) 多頭：手刻（拆頭 → 各自 attention → 接回 → 投影）vs model.CausalSelfAttention
    attn = CausalSelfAttention(GPTConfig(block_size=T, n_embd=C, n_head=nh)).double().eval()
    qkv = attn.c_attn(x)
    q, k, v = (t.view(B, T, nh, hs).transpose(1, 2) for t in qkv.split(C, dim=2))
    y, _ = attention_by_hand(q, k, v, causal=True)
    y_hand = attn.c_proj(y.transpose(1, 2).reshape(B, T, C))
    with torch.no_grad():
        ok &= _row(f"multi head ({nh} heads): by hand vs model", y_hand.detach(), attn(x)) < tol

    # 3) causal mask 洩漏測試：只改最後一個 token，前面位置的輸出應該完全不變
    x2 = x.clone()
    x2[:, -1] = torch.randn(B, C, dtype=torch.float64)
    with torch.no_grad():
        for causal in (True, False):
            attn.causal = causal
            d = (attn(x)[:, :-1] - attn(x2)[:, :-1]).abs().max().item()
            print(f"{'change last token, causal=' + str(causal):<44} earlier outputs moved by {d:.2e}")
            ok &= (d < tol) if causal else (d > tol)

    print("attention check passed" if ok else "attention check FAILED")
    return bool(ok)


def show(out_dir, text, layer=-1, head=None, topk=3, data_dir=None):
    """印出 checkpoint 在某一層、每個位置注意力權重最高的前文位置。head=None 時對所有 head 取平均。"""
    import torch

    from .model import GPT, GPTConfig
    from .train import load_codec

    ckpt = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location="cpu")
    model = GPT(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    model.eval()
    with open(os.path.join(data_dir or ckpt["config"]["data_dir"], "meta.pkl"), "rb") as f:
        encode, decode = load_codec(pickle.load(f))
    ids = encode(text)[-model.config.block_size:]
    idx = torch.tensor(ids, dtype=torch.long)[None]
    tokens = [decode([i]) for i in ids]

    blocks = model.transformer.h
    layer = layer % len(blocks)
    nh, C = model.config.n_head, model.config.n_embd
    with torch.no_grad():
        x = model.embed(idx)
        for block in blocks[:layer]:
            x = block(x)
        a = blocks[layer].attn
        q, k, v = (t.view(1, len(ids), nh, C // nh).transpose(1, 2) for t in a.c_attn(blocks[layer].ln_1(x)).split(C, dim=2))
        _, w = attention_by_hand(q, k, v, causal=a.causal)       # (1, nh, T, T)
    w = w[0].mean(0) if head is None else w[0, head]
    print(f"layer {layer}, head {'mean' if head is None else head}: query token → top-{topk} keys (weight)")
    show_tok = lambda t: repr(t)[1:-1]
    for t in range(len(ids)):
        vals, pos = torch.topk(w[t], min(topk, w.size(-1)))
        hits = "  ".join(f"{show_tok(tokens[p])}@{p} {v_:.2f}" for v_, p in zip(vals.tolist(), pos.tolist()) if v_ > 0)
        print(f"{t:>3} {show_tok(tokens[t]):<4} → {hits}")
    return w
