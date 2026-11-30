"""最小 GPT（decoder-only Transformer），參考 Karpathy nanoGPT 重寫並加上中文註解。

用 Search Engine 的語言理解這個模型：
- token embedding  ≈ 每個 term 的向量表示（取代 one-hot 的詞典 id）
- self-attention   ≈ 每個位置對「前文」做一次 soft retrieval：
    Q（這個位置為了預測下一個字，還需要從前文找到什麼資訊）· K（前文每個位置有哪些特徵可以被找到）
    → 相關度分數 → softmax 成權重 → 加權取 V（前文每個位置被挑中時交出去的資料）
  causal mask 確保只能檢索「過去」。統計式 n-gram 語言模型只看前 n-1 個字；這裡每個位置都能看整個 context，
  而且「看哪裡」是學出來的。
- MLP              ≈ 每個位置自己的特徵轉換（不跨位置），大部分參數與「知識」在這。
- lm_head          ≈ 對整個詞典打分數，取 softmax 得到下一個 token 的機率分佈。
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 256      # context 長度（N-gram 的 n）
    vocab_size: int = 65       # 詞典大小
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False         # LayerNorm / Linear 是否帶 bias（不帶較快也略好）
    # 消融實驗（ablation）用的開關：關掉某個元件，看 val loss 怎麼變
    use_pos_emb: bool = True   # False = 不加 position embedding，模型只能靠 causal mask 間接推位置
    causal: bool = True        # False = 拿掉 causal mask，訓練時可以「偷看答案」（val loss 假性下降）


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        # 一次算出 Q, K, V（3 個矩陣合併成一次 matmul，對 GPU 友善）
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.n_head, self.n_embd, self.dropout, self.causal = cfg.n_head, cfg.n_embd, cfg.dropout, cfg.causal
        # PyTorch 2 的 scaled_dot_product_attention 在 A100 上會走 FlashAttention kernel
        self.flash = hasattr(F, "scaled_dot_product_attention")
        if not self.flash:
            mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
            self.register_buffer("bias", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.size()  # batch, time(序列長度), channel(n_embd)
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # 拆成多頭：(B, nh, T, hs)，每個 head 是一個獨立的「檢索子空間」
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=self.causal)
        else:
            # 手寫版本：QK^T / sqrt(d) → mask 未來 → softmax → 乘 V
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if self.causal:
                att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # 多頭結果接回來
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LN Transformer block：x + attn(ln(x))，再 x + mlp(ln(x))。
    residual（x + ...）讓梯度有一條高速公路直通底層，深網路才訓練得動。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.config = cfg
        modules = dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),   # token embedding
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
        )
        if cfg.use_pos_emb:
            modules["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)  # position embedding（第幾個位置）
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # weight tying：輸入 embedding 與輸出層共用權重（「讀」與「寫」用同一本詞典），省參數
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):  # GPT-2 論文：residual 投影依層數縮小初始化
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and "wpe" in self.transformer:
            n -= self.transformer.wpe.weight.numel()
        return n

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def embed(self, idx):
        """token embedding（+ position embedding），即進入第一個 Block 前的 x。"""
        B, T = idx.size()
        assert T <= self.config.block_size, f"序列長度 {T} 超過 block_size {self.config.block_size}"
        x = self.transformer.wte(idx)
        if "wpe" in self.transformer:
            x = x + self.transformer.wpe(torch.arange(0, T, dtype=torch.long, device=idx.device))
        return self.transformer.drop(x)

    def forward(self, idx, targets=None):
        x = self.embed(idx)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])  # 推論時只需要最後一個位置
            loss = None
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # 2D 以上的權重（matmul/embedding）做 weight decay，bias/LayerNorm 不做
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        nodecay = [p for p in params if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": nodecay, "weight_decay": 0.0}]
        fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=fused)

    def estimate_mfu(self, fwdbwd_per_iter, dt, peak_flops=312e12):
        """peak_flops 要用實際 GPU 的理論峰值（見 gpu_peak_flops），預設是 A100 bf16。"""
        """Model FLOPs Utilization：實際吞吐 / 硬體峰值。A100 bf16 峰值約 312 TFLOPS。
        這是判斷「A100 有沒有被餵飽」最直接的指標。"""
        cfg = self.config
        N = self.num_params()
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_iter = flops_per_token * T * fwdbwd_per_iter
        return (flops_per_iter / dt) / peak_flops

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_token=None, stop_seq=None):
        """一次生成一個 token：只用最後一個位置的輸出打分數，接到序列後面再重來。
        temperature=0 為 greedy（取分數最高的）；stop_token 生成到它就停（batch 全部都生成到才停）；
        stop_seq 是多個 token 的結尾（例如 "\n\n"），新生成的部分出現它就停（batch 只有一筆時）。"""
        start = idx.size(1)
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature == 0:
                nxt = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
            if stop_token is not None and bool((nxt == stop_token).all()):
                break
            if stop_seq and idx.size(0) == 1 and idx.size(1) - start >= len(stop_seq) \
                    and idx[0, -len(stop_seq):].tolist() == list(stop_seq):
                break
        return idx


# NVIDIA 規格表上的 dense（不含 sparsity）張量運算峰值，單位 FLOPS。MFU = 實際吞吐 / 這個值
PEAK_FLOPS = {
    ("A100", "bfloat16"): 312e12, ("A100", "float16"): 312e12, ("A100", "float32"): 19.5e12,
    ("H100", "bfloat16"): 989e12, ("H100", "float16"): 989e12,
    ("L4", "bfloat16"): 121e12, ("L4", "float16"): 121e12, ("L4", "float32"): 30.3e12,
    ("T4", "float16"): 65e12, ("T4", "float32"): 8.1e12,
}


def gpu_peak_flops(device_name, dtype):
    """依 GPU 名稱與 dtype 找峰值；不認得就回傳 None（不算 MFU，避免印出誤導的數字）。"""
    import re

    name = (device_name or "").upper()
    for (gpu, dt), flops in PEAK_FLOPS.items():
        # 整個型號比對：「NVIDIA L4」算 L4，「NVIDIA L40S」不算；「A100-SXM4-40GB」算 A100
        if dt == dtype and re.search(rf"(?<![A-Z0-9]){gpu}(?![0-9])", name):
            return flops
    return None
