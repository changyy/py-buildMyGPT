"""把一次訓練的 log.jsonl 整理成 JOURNAL.md 草稿。數字全部來自 log，只留下「機器」與「心得」給人填。

  buildmygpt summary runs/<run>
"""
import datetime as _dt
import json
import os

MODEL_KEYS = ["n_layer", "n_head", "n_embd", "block_size", "batch_size", "gradient_accumulation_steps",
              "dropout", "learning_rate", "max_iters"]
ABLATION_DEFAULTS = {"use_pos_emb": True, "causal": True}


def summarize(run_dir, name=None):
    path = os.path.join(run_dir, "log.jsonl")
    events = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    # log.jsonl 是 append：同一個 out_dir 重新從頭訓練時，只看最後一次 scratch 之後的紀錄（之後的 resume 算同一次）
    scratch = [i for i, e in enumerate(events) if e["event"] == "start" and e["config"].get("init_from") != "resume"]
    if scratch:
        events = events[scratch[-1]:]
    starts = [e for e in events if e["event"] == "start"]
    evals = [e for e in events if e["event"] == "eval"]
    ends = [e for e in events if e["event"] == "end"]
    if not starts:
        raise ValueError(f"{path}: no start event")
    first, last_start = starts[0], starts[-1]
    c = last_start["config"]
    name = name or os.path.basename(os.path.normpath(run_dir))
    date = _dt.date.fromtimestamp(first["time"]).isoformat()

    # 架構以實際建出的模型為準（finetune / resume 時來自 checkpoint，不是 config 預設值）
    arch = dict(c, **last_start.get("model_args", {}))
    keys = MODEL_KEYS
    if c.get("init_from") == "finetune" and "model_args" not in last_start:
        keys = [k for k in MODEL_KEYS if k not in ("n_layer", "n_head", "n_embd")]  # 舊 log：架構在 init_ckpt 裡，不能用 config 預設值
    model = " ".join(f"{k}={arch[k]}" for k in keys if k in arch)
    if c.get("init_from") == "finetune":
        model += f", fine-tuned from {c.get('init_ckpt')}"
    if c.get("task", "lm") != "lm":
        model += f", task={c['task']}"
    ablation = " ".join(f"{k}={arch[k]}" for k, v in ABLATION_DEFAULTS.items() if k in arch and arch[k] != v)
    lines = [
        f"## {date} — {name}",
        "- machine: <fill in>",
        f"- device: {last_start['device']}"
        + (f" ({last_start['gpu']})" if last_start.get("gpu") not in (None, "", last_start["device"]) else "")
        + f", dtype {last_start['dtype']}"
        + (", torch.compile" if c.get("compile") else ""),
        f"- data: {c['data_dir']}",
        f"- model: {last_start['params'] / 1e6:.2f}M params, {model}" + (f", ablation: {ablation}" if ablation else ""),
    ]
    if evals:
        best = min(evals, key=lambda e: e["val_loss"])
        final = evals[-1]
        wall = sum(e["elapsed_s"] for e in ends) if ends else final["elapsed_s"]
        res = (f"- results: best val {best['val_loss']:.4f} @ {best['iter']:,}, final val {final['val_loss']:.4f}"
               f" (train {final['train_loss']:.4f}) @ {final['iter']:,}, wall time {wall:.0f} s")
        tokens = final["iter"] * c["batch_size"] * c.get("gradient_accumulation_steps", 1) * c["block_size"]
        if wall > 0 and final["iter"] > 0:
            res += f", ~{tokens / wall:,.0f} tok/s (incl. eval)"
        mfus = [e["mfu"] for e in evals if e.get("mfu", -1) > 0]
        if mfus:
            res += f", MFU {mfus[-1] * 100:.1f}%"
        lines.append(res)
        if final["val_loss"] > best["val_loss"] * 1.01:  # 1% 以內視為雜訊
            lines.append(f"- note: val loss rose after iter {best['iter']:,} (ckpt.pt keeps the best one)")
    else:
        lines.append("- results: no eval yet")
    if len(starts) > 1:
        lines.append(f"- resumed {len(starts) - 1} time(s)")
    sample_path = os.path.join(run_dir, "sample.txt")
    if os.path.exists(sample_path):
        sample = open(sample_path, encoding="utf-8").read().strip().splitlines()
        head = " / ".join(line.strip() for line in sample if line.strip())[:160]
        lines.append(f"- sample: {head}")
    lines.append("- takeaway: <fill in>")
    return "\n".join(lines)
