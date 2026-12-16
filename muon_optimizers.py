"""合成实验的 NumPy 实现。这里的 Muon 用最大奇异值做归一化。"""
from __future__ import annotations

import numpy as np

# 沿用 Jordan 实现的五次式系数。
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz5(
    G: np.ndarray,
    steps: int = 5,
    eps: float = 1e-7,
) -> np.ndarray:
    """用有限步 Newton–Schulz 近似 G 的极因子。

    五次式会放大较小的奇异值。迭代五步后，有些奇异值仍会远离 1。
    """
    assert G.ndim == 2, f"Newton-Schulz 仅支持二维矩阵,收到 {G.shape}"
    a, b, c = NS_COEFFS
    X = G.astype(np.float64).copy()
    # 本实验用最大奇异值作分母，Jordan 版在这里用 Frobenius 范数。
    X /= np.linalg.norm(X, ord=2) + eps
    transposed = False
    if X.shape[0] > X.shape[1]:
        # 让循环中的 Gram 矩阵只占 min(m, n)² 个元素。
        X = X.T
        transposed = True
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon:
    """矩阵版 Muon，默认用 Nesterov 动量构造正交化的输入。"""

    name = "Muon"

    def __init__(self, m_out: int, n_in: int, lr: float = 0.02, momentum: float = 0.95,
                 weight_decay: float = 0.0, nesterov: bool = True, ns_steps: int = 5):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        # 只放大行多列少的权重矩阵更新。
        self.scale = np.sqrt(max(1.0, m_out / n_in))
        self.buf = None

    def step(self, W: np.ndarray, G: np.ndarray, lr_scale: float = 1.0) -> np.ndarray:
        if self.buf is None:
            self.buf = np.zeros_like(G)
        buf = self.momentum * self.buf + G
        self.buf = buf
        # 普通动量直接送 buf，Nesterov 则把当前梯度再加进来。
        d = G + self.momentum * buf if self.nesterov else buf
        O = zeropower_via_newtonschulz5(d, steps=self.ns_steps)
        # 权重衰减从旧 W 单独扣除。
        lr = self.lr * lr_scale
        return W - lr * self.scale * O - lr * self.weight_decay * W


class MuonNoMomentum:
    """用于实验对照。把当前梯度直接送进 Newton–Schulz。"""

    name = "Muon(β=0)"

    def __init__(self, m_out: int, n_in: int, lr: float = 0.02, weight_decay: float = 0.0,
                 ns_steps: int = 5):
        self.lr = lr
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.scale = np.sqrt(max(1.0, m_out / n_in))

    def step(self, W: np.ndarray, G: np.ndarray, lr_scale: float = 1.0) -> np.ndarray:
        O = zeropower_via_newtonschulz5(G, steps=self.ns_steps)
        lr = self.lr * lr_scale
        return W - lr * self.scale * O - lr * self.weight_decay * W


class SGD:
    name = "SGD"

    def __init__(self, lr: float = 0.05, momentum: float = 0.9):
        self.lr = lr
        self.momentum = momentum
        self.buf = None

    def step(self, W: np.ndarray, G: np.ndarray, lr_scale: float = 1.0) -> np.ndarray:
        if self.momentum > 0:
            if self.buf is None:
                self.buf = np.zeros_like(G)
            self.buf = self.momentum * self.buf + G
            d = self.buf
        else:
            d = G
        return W - self.lr * lr_scale * d


class Adam:
    name = "Adam"

    def __init__(self, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8):
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, W: np.ndarray, G: np.ndarray, lr_scale: float = 1.0) -> np.ndarray:
        b1, b2 = self.betas
        if self.m is None:
            self.m = np.zeros_like(G)
            self.v = np.zeros_like(G)
        self.t += 1
        self.m = b1 * self.m + (1 - b1) * G
        self.v = b2 * self.v + (1 - b2) * G * G
        m_hat = self.m / (1 - b1 ** self.t)
        v_hat = self.v / (1 - b2 ** self.t)
        return W - self.lr * lr_scale * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    name = "AdamW"

    def __init__(self, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01):
        super().__init__(lr, betas, eps)
        self.weight_decay = weight_decay

    def step(self, W: np.ndarray, G: np.ndarray, lr_scale: float = 1.0) -> np.ndarray:
        W1 = super().step(W, G, lr_scale)
        return W1 - self.lr * lr_scale * self.weight_decay * W
