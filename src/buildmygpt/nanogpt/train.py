"""訓練：Mac (cpu/mps) 小跑驗證、Colab A100 (cuda, bf16, torch.compile) 正式跑，同一支程式。

  buildmygpt train shakespeare_char_mac                     # 內建 config 名稱
  buildmygpt train configs/my_run.py max_iters=2000         # 自己的 config 檔 + key=value 覆蓋

config 檔就是一段 Python，只做變數指定（out_dir = "..."），相對路徑以「目前目錄」（workspace 根目錄）為準。

省 A100 點數的設計：
- time_budget_min：到時間自動存檔結束，不會因為忘記關 runtime 空燒點數
- 每次 eval 寫 log.jsonl；val loss 進步才存 ckpt.pt（先寫 .tmp 再原子替換，斷線不會留下壞檔）
- init_from="resume"：runtime 被斷線後，同一格再執行一次就從 ckpt 接著跑
"""
import ast
import json
import math
import os
import pickle
import time
from contextlib import nullcontext
from pathlib import Path

DEFAULTS = dict(
    out_dir="runs/default",
    data_dir="data/shakespeare_char",
    init_from="scratch",          # scratch | resume | finetune（從 init_ckpt 載入權重，步數與 optimizer 重新開始）
    init_ckpt="",                 # finetune 用：預訓練的 ckpt.pt 路徑
    task="lm",                    # lm：語言模型（train.bin）｜ pairs：任務微調，loss 只算 output（pairs_*.bin）
    eval_interval=250, eval_iters=100, log_interval=10,
    time_budget_min=0,            # 0 = 不限制
    early_stop_patience=0,        # >0：連續這麼多次 eval 的 val loss 沒有創新低就提早結束（0 = 不用）
    early_stop_min_delta=0.0,     # 進步要超過這個值才算數
    batch_size=64, gradient_accumulation_steps=1, block_size=256,
    n_layer=6, n_head=6, n_embd=384, dropout=0.2, bias=False,
    use_pos_emb=True, causal=True,  # ablation switches (see model.GPTConfig)
    learning_rate=1e-3, max_iters=5000, weight_decay=1e-1, beta1=0.9, beta2=0.99, grad_clip=1.0,
    decay_lr=True, warmup_iters=100, lr_decay_iters=5000, min_lr=1e-4,
    device="auto",                # auto | cpu | mps | cuda
    dtype="auto",                 # auto | float32 | bfloat16 | float16
    compile=False,
    seed=1337,
    sample_prompt="\n", sample_tokens=500,
)

BUILTIN_CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def resolve_config(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.exists():
        return p
    # 找不到檔案時退回內建 config（用檔名比對），例如 Colab 沒 clone workspace 時的 "configs/shakespeare_char_a100.py"
    builtin = BUILTIN_CONFIGS / (p.stem + ".py")
    if builtin.exists():
        return builtin
    raise FileNotFoundError(f"config not found: {name_or_path} (builtin: {', '.join(list_builtin_configs())})")


def list_builtin_configs():
    return sorted(p.stem for p in BUILTIN_CONFIGS.glob("*.py") if not p.name.startswith("_"))


def parse_config(args):
    cfg = dict(DEFAULTS)
    for arg in args:
        if "=" in arg and not arg.endswith(".py"):
            k, v = arg.split("=", 1)
            if k not in DEFAULTS:
                raise KeyError(f"unknown config key: {k}")
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                pass
            cfg[k] = v
        else:
            path = resolve_config(arg)
            scope = {}
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), {}, scope)
            unknown = [k for k in scope if not k.startswith("_") and k not in DEFAULTS]
            if unknown:
                raise KeyError(f"{path}: unknown config keys {unknown}")
            cfg.update({k: v for k, v in scope.items() if not k.startswith("_")})
    return cfg


def load_codec(meta):
    if "stoi" in meta:
        stoi, itos = meta["stoi"], meta["itos"]
        return (lambda s: [stoi.get(c, 0) for c in s]), (lambda l: "".join(itos[i] for i in l))
    import tiktoken
    enc = tiktoken.get_encoding(meta.get("encoding", "gpt2"))
    return (lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})), enc.decode


def train(args):
    import numpy as np
    import torch

    from .model import GPT, GPTConfig

    c = parse_config(args)
    device = c["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device_type = "cuda" if "cuda" in device else ("mps" if device == "mps" else "cpu")
    dtype = c["dtype"]
    if dtype == "auto":
        dtype = "bfloat16" if device_type == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    torch.manual_seed(c["seed"])
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True   # A100 TF32 tensor core
        torch.backends.cudnn.allow_tf32 = True
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    ctx = nullcontext() if device_type != "cuda" else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    out_dir, data_dir = c["out_dir"], c["data_dir"]
    os.makedirs(out_dir, exist_ok=True)
    B, T = c["batch_size"], c["block_size"]
    accum = c["gradient_accumulation_steps"]

    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    np_dtype = np.uint16 if meta["vocab_size"] < 65536 else np.uint32

    pairs = None
    if c["task"] == "pairs":
        from ..data.pairs import load_pairs
        from .tasks import pairs_batch
        if "pairs" not in meta:
            raise ValueError(f"{data_dir}/meta.pkl has no pairs info — run `buildmygpt prepare poetry` or `prepare pairs` first")
        pairs = {s: load_pairs(data_dir, s, np_dtype) for s in ("train", "val")}
        print(f"task=pairs: {len(pairs['train'][1]):,} train / {len(pairs['val'][1]):,} val examples")

    def get_batch(split):
        if pairs is not None:
            toks, idx = pairs[split]
            xb, yb = pairs_batch(toks, idx, torch.randint(len(idx), (B,)).tolist(), T)
            x, y = torch.from_numpy(xb), torch.from_numpy(yb)
            if device_type == "cuda":
                return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
            return x.to(device), y.to(device)
        data = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np_dtype, mode="r")
        ix = torch.randint(len(data) - T, (B,))
        x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
        if device_type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    iter_num, best_val_loss = 0, 1e9
    model_args = dict(n_layer=c["n_layer"], n_head=c["n_head"], n_embd=c["n_embd"], block_size=T,
                      bias=c["bias"], vocab_size=meta["vocab_size"], dropout=c["dropout"],
                      use_pos_emb=c["use_pos_emb"], causal=c["causal"])
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    ckpt = None
    if c["init_from"] == "resume" and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        if ckpt.get("weights_only"):
            raise SystemExit(f"{ckpt_path} holds weights only (downloaded for inference) — it cannot resume training; "
                             "use another out_dir or init_from='finetune'")
        for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size", "use_pos_emb", "causal"]:
            if k in ckpt["model_args"]:
                model_args[k] = ckpt["model_args"][k]
        iter_num, best_val_loss = ckpt["iter_num"], ckpt["best_val_loss"]
    elif c["init_from"] == "finetune":
        if not c["init_ckpt"] or not os.path.exists(c["init_ckpt"]):
            raise FileNotFoundError(f"init_from=finetune needs init_ckpt=<pretrained ckpt.pt>, got {c['init_ckpt']!r}")
        base = torch.load(c["init_ckpt"], map_location=device)
        for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size", "use_pos_emb", "causal"]:
            if k in base["model_args"]:
                model_args[k] = base["model_args"][k]
        if model_args["vocab_size"] != meta["vocab_size"]:
            raise ValueError("init_ckpt vocabulary differs from data_dir/meta.pkl — fine-tune data must reuse the pretraining vocabulary")
        if T > model_args["block_size"]:
            raise ValueError(f"block_size {T} > pretrained block_size {model_args['block_size']}")
    model = GPT(GPTConfig(**model_args))
    if ckpt is not None:
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
        print(f"resumed from {ckpt_path} @ iter {iter_num}")
    elif c["init_from"] == "finetune":
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in base["model"].items()})
        print(f"fine-tuning from {c['init_ckpt']} (pretrained {base['iter_num']} iters, val {base['best_val_loss']:.4f})")
        base = None
    model.to(device)
    gpu = torch.cuda.get_device_name() if device_type == "cuda" else device
    print(f"device={device} ({gpu}) dtype={dtype} params={model.num_params() / 1e6:.2f}M "
          f"tokens/iter={accum * B * T:,}")

    scaler = torch.amp.GradScaler(enabled=(dtype == "float16"))
    optimizer = model.configure_optimizers(c["weight_decay"], c["learning_rate"], (c["beta1"], c["beta2"]), device_type)
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    ckpt = None
    raw_model = model
    if c["compile"]:
        print("compiling model (~1 min)...")
        model = torch.compile(model)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(c["eval_iters"])
            for k in range(c["eval_iters"]):
                X, Y = get_batch(split)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    def get_lr(it):
        lr, wu, dec, mn = c["learning_rate"], c["warmup_iters"], c["lr_decay_iters"], c["min_lr"]
        if it < wu:
            return lr * (it + 1) / (wu + 1)
        if it > dec:
            return mn
        return mn + 0.5 * (1.0 + math.cos(math.pi * (it - wu) / (dec - wu))) * (lr - mn)

    def save_ckpt():
        torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "model_args": model_args,
                    "iter_num": iter_num, "best_val_loss": best_val_loss, "config": c}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    log_f = open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8")

    def log(obj):
        log_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        log_f.flush()

    from .model import gpu_peak_flops
    peak = gpu_peak_flops(gpu, dtype) if device_type == "cuda" else None
    if device_type == "cuda" and not peak:
        print(f"MFU not reported: no peak-FLOPS entry for {gpu} / {dtype}")
    log({"event": "start", "time": time.time(), "device": device, "gpu": gpu, "dtype": dtype,
         "params": raw_model.num_params(), "model_args": model_args, "peak_flops": peak, "config": c})
    t_start = t0 = time.time()
    X, Y = get_batch("train")
    local_iter, running_mfu = 0, -1.0
    budget = c["time_budget_min"] * 60
    stale = 0  # 連續幾次 eval 沒有創新低（early stopping 用）
    while True:
        lr = get_lr(iter_num) if c["decay_lr"] else c["learning_rate"]
        for g in optimizer.param_groups:
            g["lr"] = lr
        budget_hit = bool(budget) and (time.time() - t_start) > budget
        if iter_num % c["eval_interval"] == 0 or iter_num >= c["max_iters"] or budget_hit:
            losses = estimate_loss()
            elapsed = time.time() - t_start
            print(f"[eval] iter {iter_num}: train {losses['train']:.4f}  val {losses['val']:.4f}  ({elapsed / 60:.1f} min)")
            log({"event": "eval", "iter": iter_num, "train_loss": losses["train"], "val_loss": losses["val"],
                 "lr": lr, "elapsed_s": elapsed, "mfu": running_mfu})
            if losses["val"] < best_val_loss - c["early_stop_min_delta"] and iter_num > 0:
                best_val_loss = losses["val"]
                save_ckpt()
                print(f"  saved {ckpt_path}")
                stale = 0
            elif iter_num > 0:
                stale += 1
        early_stop = c["early_stop_patience"] > 0 and stale >= c["early_stop_patience"]
        if iter_num >= c["max_iters"] or budget_hit or early_stop:
            if budget_hit:
                print(f"time budget {c['time_budget_min']} min reached, stop.")
            if early_stop:
                print(f"early stop: val loss has not improved for {stale} evals (best {best_val_loss:.4f}), stop at iter {iter_num}.")
                log({"event": "early_stop", "iter": iter_num, "best_val_loss": best_val_loss, "stale_evals": stale})
            break
        for _ in range(accum):
            with ctx:
                _, loss = model(X, Y)
                loss = loss / accum
            X, Y = get_batch("train")  # 先抓下一批，讓 CPU 取資料與 GPU 計算重疊
            scaler.scale(loss).backward()
        if c["grad_clip"]:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        t1 = time.time()
        dt, t0 = t1 - t0, t1
        if iter_num % c["log_interval"] == 0:
            lossf = loss.item() * accum
            if local_iter >= 5 and device_type == "cuda":
                if peak:
                    mfu = raw_model.estimate_mfu(B * accum, dt, peak_flops=peak)
                    running_mfu = mfu if running_mfu < 0 else 0.9 * running_mfu + 0.1 * mfu
            print(f"iter {iter_num}: loss {lossf:.4f}, {dt * 1000:.0f}ms, {B * accum * T / dt:,.0f} tok/s"
                  + (f", mfu {running_mfu * 100:.1f}%" if running_mfu > 0 else ""))
        iter_num += 1
        local_iter += 1

    # 生成樣本用 val 最好的那份權重（存在 ckpt.pt），而不是最後一步的權重：訓練後段若已 overfit，最後的權重會背出訓練資料
    sampled_from = iter_num
    if os.path.exists(ckpt_path):
        best = torch.load(ckpt_path, map_location=device)
        raw_model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in best["model"].items()})
        sampled_from = best["iter_num"]
        best = None
    print(f"sampling from the best checkpoint (iter {sampled_from})")
    raw_model.eval()
    encode, decode = load_codec(meta)
    if pairs is not None:
        # 任務模型的樣本：拿 val 前幾筆，比較標準答案與模型寫的（greedy）
        from .tasks import complete
        toks, idx = pairs["val"]
        rows = []
        for s, ps, os_, e in idx[:8].tolist():
            inp, ref = decode(toks[s:ps].tolist()), decode(toks[os_:e].tolist()).split(meta["pairs"]["end"])[0]
            with torch.no_grad(), ctx:
                gen = complete(raw_model, encode, decode, inp, meta["pairs"]["prompt"], meta["pairs"]["end"], device=device)
            rows.append(f"input:     {inp[:80].replace(chr(10), ' / ')}\nreference: {ref}\ngenerated: {gen}\n")
        sample = "\n".join(rows)
    else:
        x = torch.tensor(encode(c["sample_prompt"]), dtype=torch.long, device=device)[None, ...]
        with torch.no_grad(), ctx:
            y = raw_model.generate(x, c["sample_tokens"], temperature=0.8, top_k=200)
        sample = decode(y[0].tolist())
    Path(out_dir, "sample.txt").write_text(sample, encoding="utf-8")
    log({"event": "end", "iter": iter_num, "best_val_loss": best_val_loss, "elapsed_s": time.time() - t_start,
         "sampled_from_iter": sampled_from})
    log_f.close()
    print("-" * 40)
    print(sample)
    return best_val_loss
