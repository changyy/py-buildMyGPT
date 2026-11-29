"""micrograd 實驗：gradcheck（對照 PyTorch）與 two-moons 二元分類。"""
import math
import random
import time

from .engine import Value
from .nn import MLP


def gradcheck(tol: float = 1e-9) -> bool:
    """同一串運算分別用 micrograd 與 PyTorch(double) 算，比對 forward 值與梯度。"""
    import torch

    def expr(a, b, relu, tanh, exp, log):
        c = a + b
        d = a * b + b ** 3
        c = c + c + 1
        c = c + 1 + c + (-a)
        d = d + d * 2 + relu(b + a)
        d = d + 3 * d + relu(b - a)
        e = c - d
        f = e ** 2
        g = f / 2.0
        g = g + 10.0 / f
        return tanh(g * 0.01) + log(exp(a * 0.1))

    a, b = Value(-4.0), Value(2.0)
    h = expr(a, b, Value.relu, Value.tanh, Value.exp, Value.log)
    h.backward()
    ta = torch.tensor(-4.0, dtype=torch.double, requires_grad=True)
    tb = torch.tensor(2.0, dtype=torch.double, requires_grad=True)
    th = expr(ta, tb, torch.relu, torch.tanh, torch.exp, torch.log)
    th.backward()
    ok_all = True
    for name, mine, ref in [("h", h.data, th.item()), ("dh/da", a.grad, ta.grad.item()), ("dh/db", b.grad, tb.grad.item())]:
        ok = abs(mine - ref) < tol
        ok_all &= ok
        print(f"{name:6s} micrograd={mine:+.10f}  torch={ref:+.10f}  {'OK' if ok else 'MISMATCH'}")
    print("gradcheck passed" if ok_all else "gradcheck FAILED")
    return ok_all


def make_moons(n=100, noise=0.1, seed=1337):
    rnd = random.Random(seed)
    X, y = [], []
    half = n // 2
    for i in range(n):
        t = math.pi * (i % half) / half
        if i < half:
            x0, x1, label = math.cos(t), math.sin(t), -1
        else:
            x0, x1, label = 1 - math.cos(t), 1 - math.sin(t) - 0.5, 1
        X.append([x0 + rnd.gauss(0, noise), x1 + rnd.gauss(0, noise)])
        y.append(label)
    return X, y


def train_moons(steps: int = 100, n: int = 100, seed: int = 1337):
    """純 Python 訓練 2-16-16-1 MLP。SVM max-margin loss + L2，學習率線性遞減。回傳 (loss, acc)。"""
    random.seed(seed)
    X, y = make_moons(n, 0.1, seed)
    model = MLP(2, [16, 16, 1])
    params = model.parameters()
    print(f"parameters: {len(params)}")
    t0 = time.time()
    total = acc = None
    for k in range(steps):
        scores = [model(x) for x in X]
        losses = [(1 + -yi * si).relu() for yi, si in zip(y, scores)]
        total = sum(losses) * (1.0 / len(losses)) + 1e-4 * sum(p * p for p in params)
        acc = sum((yi > 0) == (si.data > 0) for yi, si in zip(y, scores)) / len(y)
        model.zero_grad()
        total.backward()
        lr = 1.0 - 0.9 * k / steps
        for p in params:
            p.data -= lr * p.grad
        if k % 10 == 0 or k == steps - 1:
            print(f"step {k:3d}  loss {total.data:.4f}  accuracy {acc * 100:.0f}%")
    print(f"elapsed {time.time() - t0:.1f}s (pure python, single core)")
    return total.data, acc
