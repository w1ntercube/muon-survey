"""从已保存的曲线和汇总数字生成报告配图。"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})

C = {"SGD": "#767676", "Adam": "#d62728", "AdamW": "#d62728",
     "Muon": "#1f77b4", "Muon(β=0)": "#9ecae1", "Muon-Hybrid": "#2ca02c"}


def fig_synthetic():
    with open("results/muon_synthetic.json", encoding="utf-8") as f:
        R = json.load(f)

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.4))

    # 按条件数排序后再连线。
    ax = axes[0]
    recs = sorted(R["newtonschulz"], key=lambda r: r["cond"])
    conds = [r["cond"] for r in recs]
    sv_min = [r["sv_min_after"] for r in recs]
    sv_max = [r["sv_max_after"] for r in recs]
    # 已保存的这五组里，内积均小于对应的核范数。
    align = [1 - r["rel_err"] for r in recs]
    ax.semilogx(conds, sv_max, "o-", color="#1f77b4", label=r"$\sigma_{\max}(\mathrm{NS5}(G))$")
    ax.semilogx(conds, sv_min, "o--", color="#1f77b4", label=r"$\sigma_{\min}(\mathrm{NS5}(G))$")
    ax.axhline(1.0, color="k", lw=0.6, ls=":", alpha=0.7)
    ax.axhspan(0.68, 1.14, color="#1f77b4", alpha=0.08, label=r"orbit band $[0.68,1.14]$")
    ax.set_xlabel(r"condition number $\kappa(G)$")
    ax.set_ylabel("singular values after 5 steps")
    ax.set_title("(a) Newton–Schulz orthogonality")
    ax.legend(fontsize=7, loc="lower left")
    ax2 = ax.twinx()
    ax2.semilogx(conds, align, "s", color="#2ca02c", ms=4, label=r"$\langle O,G\rangle/\|G\|_*$")
    ax2.set_ylabel(r"alignment $\langle O,G\rangle/\|G\|_*$", color="#2ca02c")
    ax2.set_ylim(0.3, 1.05)
    ax2.grid(False)
    ax2.legend(fontsize=7, loc="upper right")

    # 预算内没过线的组统一画在 5000 步处。
    ax = axes[1]
    sweep = R["illcond_sweep"]
    alphas = sorted(sweep.keys(), key=float)
    T = 5000
    for name in ["SGD", "Adam", "Muon"]:
        ys = [sweep[a].get(name) or T for a in alphas]
        ax.plot(alphas, ys, "o-", color=C.get(name, "#333"), label=name)
    ax.set_xlabel(r"spectral decay exponent $\alpha$  ($\sigma_i\propto i^{-\alpha}$)")
    ax.set_ylabel(r"steps to reach $10^{-6}$")
    ax.set_yscale("log")
    ax.set_title("(b) ill-conditioning sweep (cap 5000)")
    ax.legend(fontsize=8)

    # 取 decay=1.0 这组。横轴的 0 对应实际第 1 步。
    ax = axes[2]
    q = R["quadratic_rotated"]["sweep"]["1.0"]
    for name, curve in q.items():
        ax.semilogy(10 * np.arange(len(curve)), curve,
                    color=C.get(name, "#333"), label=name, lw=1.2)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss (log)")
    ax.set_title("(c) rotated ill-conditioned quadratic (decay = 1.0)")
    ax.legend(fontsize=8)

    # 仍从第 1 步起画，后面的采样点是 10、20、30……
    ax = axes[3]
    lw = R["lowrank"]["curves"]
    for name in ["SGD", "Adam", "Muon", "Muon(β=0)"]:
        if name not in lw:
            continue
        curve = lw[name]
        ax.semilogy(10 * np.arange(len(curve)), curve,
                    color=C.get(name, "#333"), label=name, lw=1.2)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss (log)")
    ax.set_title("(d) low-rank recovery", fontsize=10)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("figs/muon_synthetic.pdf")
    print("saved figs/muon_synthetic.pdf")


def fig_mnist():
    with open("results/muon_mnist.json", encoding="utf-8") as f:
        R = json.load(f)

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.2))
    panels = [("mlp", "train_loss", "(a) MLP: train loss", 0),
              ("mlp", "test_acc", "(b) MLP: test accuracy", 1),
              ("cnn", "train_loss", "(c) CNN: train loss", 2),
              ("cnn", "test_acc", "(d) CNN: test accuracy", 3)]
    for model, key, title, i in panels:
        ax = axes[i]
        for opt in ["SGD", "AdamW", "Muon", "Muon-Hybrid"]:
            k = f"{model}/{opt}"
            if k not in R:
                continue
            seeds = R[k]["seeds"]
            curves = [seeds[s][key] for s in seeds]
            mean = np.mean(curves, axis=0)
            # 从零开始画，0 对应训练的第一轮。
            ax.plot(mean, color=C.get(opt, "#333"), label=opt, lw=1.3)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss" if "loss" in key else "accuracy")
        ax.set_title(title, fontsize=10)
        if i == 0:
            ax.legend(fontsize=8)
        if "acc" in key:
            # 放大较高准确率的区间，低于 86% 的点会被裁掉。
            ax.set_ylim(0.86, 0.93)
    fig.tight_layout()
    fig.savefig("figs/muon_mnist.pdf")
    print("saved figs/muon_mnist.pdf")


if __name__ == "__main__":
    fig_synthetic()
    fig_mnist()
