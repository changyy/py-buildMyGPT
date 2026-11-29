"""tiny shakespeare（約 1MB）字元級語料：驗證整條管線用，Mac 幾分鐘就能看到 loss 下降。"""
import os
import pickle

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def prepare(out="data/shakespeare_char"):
    import numpy as np
    import requests

    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "input.txt")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(requests.get(URL, timeout=60).text)
    data = open(path, encoding="utf-8").read()
    chars = sorted(set(data))
    stoi = {ch: i for i, ch in enumerate(chars)}
    ids = np.array([stoi[ch] for ch in data], dtype=np.uint16)
    n = int(len(ids) * 0.9)
    ids[:n].tofile(os.path.join(out, "train.bin"))
    ids[n:].tofile(os.path.join(out, "val.bin"))
    with open(os.path.join(out, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": len(chars), "stoi": stoi, "itos": dict(enumerate(chars))}, f)
    stats = {"chars": len(data), "vocab_size": len(chars), "train_tokens": n, "val_tokens": len(ids) - n}
    print(stats)
    return stats
