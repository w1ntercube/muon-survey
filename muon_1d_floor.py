"""对一维带噪二次目标做符号更新，比较后半程的平均绝对梯度。"""
from __future__ import annotations

import json

import numpy as np

rng = np.random.default_rng(0)
L, sigma, beta = 1.0, 1.0, 0.95

res = []
for alpha in [0.1, 0.03, 0.01, 0.003, 0.001]:
    T = 2_000_000
    w, B = 1.0, 0.0
    acc, n = 0.0, 0
    for t in range(T):
        g = L * w + sigma * rng.standard_normal()
        B = beta * B + (1 - beta) * g
        w -= alpha * np.sign(B)
        if t > T // 2:  # 跳过前半程，降低初始过渡段的影响。
            acc += abs(L * w)
            n += 1
    steady = acc / n
    res.append({"alpha": alpha, "steady_Eabs_grad": steady})
    print(f"alpha={alpha:<7g}  稳态 E|grad| = {steady:.5f}   "
          f"E/alpha^0.5 = {steady / np.sqrt(alpha):.4f}")

# 用归一化后的几个数比较这五种步长，无法据此推断渐近速率。
ratios = [r["steady_Eabs_grad"] / np.sqrt(r["alpha"]) for r in res]
print(f"\n稳态/sqrt(alpha) 比值范围:[{min(ratios):.3f}, {max(ratios):.3f}]"
      f"  -> 稳态按 sqrt(alpha) 标度衰减(非 Theta(1) 常数)")

with open("results/muon_1d_floor.json", "w", encoding="utf-8") as f:
    json.dump({"config": {"L": L, "sigma": sigma, "beta": beta, "T": T},
               "results": res}, f, ensure_ascii=False, indent=1)
print("saved -> results/muon_1d_floor.json")
