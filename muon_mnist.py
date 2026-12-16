"""Fashion-MNIST 原实验脚本，每个模型和优化器组合跑三个种子。

结果写入 results/muon_mnist.json。再次运行时会跳过已完成的组合。
原实验中的备用 AdamW 参数存在梯度清零问题，见 MuonTorch。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULT_PATH = "results/muon_mnist.json"
EPOCHS = 20
SEEDS = [0, 1, 2]

# 和合成实验用同一组五次式系数。
_A, _B, _C = 3.4445, -4.7750, 2.0315


def zeropower_ns5_torch(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """先按最大奇异值归一化，再在 float32 下计算指定步数。"""
    X = G.float()
    X = X / (torch.linalg.matrix_norm(X, ord=2) + 1e-7)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    for _ in range(steps):
        A = X @ X.T
        B = _B * A + _C * (A @ A)
        X = _A * X + B @ X
    if transposed:
        X = X.T
    return X


class MuonTorch(torch.optim.Optimizer):
    """矩阵权重走 Muon，交给备用更新的参数走 AdamW。

    卷积核按输出通道排成二维矩阵，算完更新再恢复成卷积核的形状。
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 weight_decay=0.0, ns_steps=5, adamw_groups=None):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)
        # 原实验把这组参数放在 param_groups 外。沿用继承的 zero_grad() 时，
        # 它们的梯度会留到下一个批次。
        self.adamw_params = list(adamw_groups) if adamw_groups else []
        if self.adamw_params:
            self.adamw_state = {"m": {}, "v": {}, "t": 0}

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            wd, ns = group["weight_decay"], group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                orig_shape = g.shape
                # 第一维仍是输出通道，其余三个维度拼成一列索引。
                if g.ndim == 4:
                    g = g.reshape(g.shape[0], -1)
                if g.ndim != 2:
                    continue
                state = self.state[p]
                if "mom" not in state:
                    state["mom"] = torch.zeros_like(g)
                buf = state["mom"].mul_(mom).add_(g)
                d = g.add(buf, alpha=mom) if group["nesterov"] else buf
                d = zeropower_ns5_torch(d.float(), steps=ns)
                fan_out, fan_in = g.shape
                scale = max(1.0, fan_out / fan_in) ** 0.5
                upd = (-lr * scale) * d
                if upd.shape != orig_shape:
                    upd = upd.reshape(orig_shape)
                p.mul_(1 - lr * wd)
                p.add_(upd)
        # 用单独的动量和二阶矩更新备用参数。
        if self.adamw_params:
            st = self.adamw_state
            st["t"] += 1
            b1, b2, eps, lr_a, wd_a = 0.9, 0.999, 1e-8, 3e-4, 0.01
            for p in self.adamw_params:
                if p.grad is None:
                    continue
                g = p.grad
                if p not in st["m"]:
                    st["m"][p] = torch.zeros_like(g)
                    st["v"][p] = torch.zeros_like(g)
                st["m"][p].mul_(b1).add_(g, alpha=1 - b1)
                st["v"][p].mul_(b2).addcmul_(g, g, value=1 - b2)
                mhat = st["m"][p] / (1 - b1 ** st["t"])
                vhat = st["v"][p] / (1 - b2 ** st["t"])
                p.mul_(1 - lr_a * wd_a)
                p.addcdiv_(mhat, vhat.sqrt().add_(eps), value=-lr_a)


class MLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)   # Muon 将这组卷积核看成 32 × 9 矩阵。
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)  # 对应的 Muon 矩阵为 64 × 288。
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def load_fashion_mnist(batch=128, root="./data"):
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)
    xtr = (tr.data.float() / 255.0 - 0.2860).div(0.3530).unsqueeze(1)
    xte = (te.data.float() / 255.0 - 0.2860).div(0.3530).unsqueeze(1)
    trl = DataLoader(TensorDataset(xtr, tr.targets), batch_size=batch, shuffle=True,
                     num_workers=0, drop_last=False)
    tel = DataLoader(TensorDataset(xte, te.targets), batch_size=512, shuffle=False)
    return trl, tel


def make_optimizer(name: str, model: nn.Module):
    # 把两种网络的输出层权重单独留出来，方便切换更新规则。
    matrix_params, vector_params, head_params = [], [], []
    for n, p in model.named_parameters():
        if p.ndim < 2:
            vector_params.append(p)          # 偏置
        elif "conv" in n or n.startswith("fc1"):
            matrix_params.append(p)          # 隐藏层的线性权重或卷积核
        else:
            head_params.append(p)            # fc2 的权重矩阵
    if name == "SGD":
        return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    if name == "Muon":
        # 隐藏层和输出层权重都用 Muon。
        return MuonTorch(matrix_params + head_params, lr=0.02, momentum=0.95,
                         weight_decay=0.01,
                         adamw_groups=vector_params)
    if name == "Muon-Hybrid":
        # 混合版只把隐藏层权重交给 Muon。
        return MuonTorch(matrix_params, lr=0.02, momentum=0.95, weight_decay=0.01,
                         adamw_groups=head_params + vector_params)
    raise ValueError(name)


def train_one(name: str, model_name: str, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = (MLP() if model_name == "mlp" else SmallCNN()).to(DEVICE)
    trl, tel = DATA
    opt = make_optimizer(name, model)
    lossfn = nn.CrossEntropyLoss()
    curve = {"train_loss": [], "test_acc": []}
    for ep in range(EPOCHS):
        model.train()
        tot, nb = 0.0, 0
        for x, y in trl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in tel:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
        curve["train_loss"].append(tot / nb)
        curve["test_acc"].append(correct / total)
        print(f"  [{model_name}/{name}/s{seed}] ep{ep + 1:2d} "
              f"loss={tot / nb:.4f} acc={correct / total:.4f}", flush=True)
    return curve


def main():
    global DATA
    os.makedirs("results", exist_ok=True)
    results = {}
    if os.path.exists(RESULT_PATH):
        with open(RESULT_PATH, encoding="utf-8") as f:
            results = json.load(f)
    DATA = load_fashion_mnist()
    jobs = [(m, o) for m in ["mlp", "cnn"] for o in ["SGD", "AdamW", "Muon", "Muon-Hybrid"]]
    for model_name, opt_name in jobs:
        key = f"{model_name}/{opt_name}"
        if key in results and len(results[key]["seeds"]) == len(SEEDS):
            print(f"skip {key} (done)")
            continue
        agg = {"seeds": {}, "epochs": EPOCHS}
        for seed in SEEDS:
            t0 = time.time()
            agg["seeds"][str(seed)] = train_one(opt_name, model_name, seed)
            print(f"  {key} seed{seed} done in {time.time() - t0:.0f}s", flush=True)
        results[key] = agg
        with open(RESULT_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
    print("all done ->", RESULT_PATH)


if __name__ == "__main__":
    main()
