"""從 ckpt.pt 生成文字。"""
import os
import pickle


def sample(out_dir, start="\n", num_samples=3, max_new_tokens=300, temperature=0.8, top_k=200, seed=42, data_dir=None):
    import torch

    from .model import GPT, GPTConfig
    from .train import load_codec

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    ckpt = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location=device)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    model.eval().to(device)
    meta_path = os.path.join(data_dir or ckpt["config"]["data_dir"], "meta.pkl")
    if not data_dir and not os.path.exists(meta_path) and os.path.exists(os.path.join(out_dir, "meta.pkl")):
        meta_path = os.path.join(out_dir, "meta.pkl")  # 從 Colab 帶回來的 run：詞典跟著模型放在 run 目錄
    with open(meta_path, "rb") as f:
        encode, decode = load_codec(pickle.load(f))
    x = torch.tensor(encode(start), dtype=torch.long, device=device)[None, ...]
    outs = []
    for _ in range(num_samples):
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
        outs.append(decode(y[0].tolist()))
        print(outs[-1])
        print("-" * 40)
    return outs
