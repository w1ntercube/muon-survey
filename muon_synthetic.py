"""生成报告里用到的合成实验结果，统一写入 muon_synthetic.json。"""
from __future__ import annotations

import json
import os

import numpy as np

from muon_optimizers import (Adam, Muon, MuonNoMomentum, SGD,
                             zeropower_via_newtonschulz5)

rng = np.random.default_rng(42)
RESULTS = {}


def make_powerlaw_spectrum(d: int, alpha: float, sigma_max: float = 1.0) -> np.ndarray:
    i = np.arange(1, d + 1, dtype=np.float64)
    return sigma_max * i ** (-alpha)


def experiment_lowrank_structured():
    """恢复秩 8 的目标矩阵，并用无噪声对照看首达时间。"""
    d1, d2, rank, T = 64, 64, 8, 3000
    U0 = np.linalg.qr(rng.standard_normal((d1, rank)))[0]
    V0 = np.linalg.qr(rng.standard_normal((d2, rank)))[0]
    C = 2.0 * U0 @ V0.T

    def loss(X):
        return 0.5 * np.sum((X - C) ** 2)

    opts = {
        "SGD": SGD(lr=0.5, momentum=0.9),
        "Adam": Adam(lr=0.02),
        "Muon": Muon(d1, d2, lr=0.02, momentum=0.95),
        "Muon(β=0)": MuonNoMomentum(d1, d2, lr=0.02),
    }
    curves = {}
    # 每种方法从同一个随机状态开始，初值和逐步噪声都相同。
    state0 = rng.bit_generator.state
    for name, opt in opts.items():
        rng.bit_generator.state = state0
        X = 2.0 * rng.standard_normal((d1, d2))
        traj = []
        for t in range(T):
            Ur = np.linalg.qr(rng.standard_normal((d1, rank)))[0]
            Vr = np.linalg.qr(rng.standard_normal((d2, rank)))[0]
            noise = 0.05 * rng.standard_normal((d1, d2)) + 0.1 * Ur @ Vr.T
            X = opt.step(X, (X - C) + noise)
            if (t + 1) % 10 == 0 or t == 0:
                traj.append(float(loss(X)))
        curves[name] = traj

    # 去掉噪声，保留原来的初值。
    X = 2.0 * rng.standard_normal((d1, d2))  # 进入对照循环后会重置随机状态，再抽一次。
    noiseless = {}
    for name, mk in [("Adam", lambda: Adam(lr=0.02)),
                     ("Muon", lambda: Muon(d1, d2, lr=0.02, momentum=0.95))]:
        rng.bit_generator.state = state0
        X = 2.0 * rng.standard_normal((d1, d2))
        opt = mk()
        t_hit = None
        for t in range(T):
            X = opt.step(X, (X - C))
            if t_hit is None and loss(X) < 1.0:
                t_hit = t + 1
        noiseless[name] = t_hit
    # 粗估沿最大奇异方向要走多少步。
    rng.bit_generator.state = state0
    X0 = 2.0 * rng.standard_normal((d1, d2))
    sv_R0 = np.linalg.svd(X0 - C, compute_uv=False)
    lr_muon = 0.02
    p_mean = 0.75  # 估算用的步幅系数。
    grind_pred = sv_R0[0] / (lr_muon * p_mean)

    RESULTS["lowrank"] = {
        "curves": curves,
        "final": {k: v[-1] for k, v in curves.items()},
        "noiseless_t_hit": noiseless,           # 逐步检查得到的首达时间
        "sigma_max_R0": float(sv_R0[0]),        # 初始残差的最大奇异值
        "grind_prediction": float(grind_pred),  # 假设步幅恒定的估算
        "config": dict(d1=d1, d2=d2, rank=rank, T=T,
                       noise="0.05 isotropic + 0.1 low-rank"),
    }
    print("[a] low-rank + structured noise  final:",
          {k: f"{v:.2e}" for k, v in RESULTS["lowrank"]["final"].items()})
    print("    noiseless t_hit:", noiseless)
    print("    sigma_max(R0)=%.2f  grind prediction=%.0f steps"
          % (sv_R0[0], grind_pred))


def experiment_quadratic_rotated():
    """每组共用一个旋转二次型，各方法独立抽取初值。"""
    d, T = 48, 6000
    sweep = {}
    for decay in [0.5, 1.0, 1.5]:
        sv = np.logspace(0, -decay * 3, d)
        U = np.linalg.qr(rng.standard_normal((d, d)))[0]
        V = np.linalg.qr(rng.standard_normal((d, d)))[0]
        L = U @ np.diag(sv) @ V.T
        LtL = L.T @ L

        def loss(X):
            return 0.5 * np.sum((L @ X) ** 2)

        opts = {
            "SGD": SGD(lr=1.9 / sv.max() ** 2, momentum=0.9),
            "Adam": Adam(lr=0.01),
            "Muon": Muon(d, d, lr=0.005, momentum=0.95),
        }
        curves = {}
        for name, opt in opts.items():
            X = rng.standard_normal((d, d)) * 0.5
            traj = []
            for t in range(T):
                X = opt.step(X, LtL @ X)
                if (t + 1) % 10 == 0 or t == 0:
                    traj.append(float(loss(X)))
            curves[name] = traj
        sweep[str(decay)] = curves
    RESULTS["quadratic_rotated"] = {
        "sweep": sweep,
        "final": {a: {k: v[-1] for k, v in c.items()} for a, c in sweep.items()},
        "config": dict(d=d, T=T, spectrum="logspace(0,-3*decay)"),
    }
    print("[b] rotated ill-conditioned quadratic  final:")
    for a, row in RESULTS["quadratic_rotated"]["final"].items():
        print(f"    decay={a}: " + "  ".join(f"{k}={v:.2e}" for k, v in row.items()))


def experiment_newtonschulz():
    """记录五步后的奇异值范围与对齐度。"""
    records = []
    for (m, n, kappa) in [(64, 48, 1.0), (64, 48, 10.0), (32, 32, 100.0),
                          (128, 16, 50.0), (16, 128, 1000.0)]:
        U = np.linalg.qr(rng.standard_normal((m, min(m, n))))[0]
        V = np.linalg.qr(rng.standard_normal((n, min(m, n))))[0]
        sv = np.logspace(0, np.log10(1.0 / kappa), min(m, n))
        G = (U * sv) @ V.T
        O = zeropower_via_newtonschulz5(G, steps=5)
        s_after = np.linalg.svd(O, compute_uv=False)
        inner = float(np.sum(O * G))
        nuclear = float(np.sum(sv))
        records.append({
            "shape": f"{m}x{n}", "cond": kappa,
            "sv_max_after": float(s_after.max()), "sv_min_after": float(s_after.min()),
            "fro_norm": float(np.linalg.norm(O, "fro")),
            "fro_ideal": float(np.sqrt(min(m, n))),
            "inner_vs_nuclear": [inner, nuclear],
            # 本组 inner 均不超过 nuclear，所以 1 - rel_err 等于对齐度。
            "rel_err": float(abs(inner - nuclear) / nuclear),
        })
    RESULTS["newtonschulz"] = records
    print("[c] Newton-Schulz 5-step:")
    for r in records:
        print(f"    {r['shape']:>9s} cond={r['cond']:>7.1f}  "
              f"sv∈[{r['sv_min_after']:.4f},{r['sv_max_after']:.4f}]  "
              f"align={1 - r['rel_err']:.4f}")


def experiment_illconditioning_sweep():
    """改变谱衰减指数，比较各方法首次过线的步数。"""
    d, T = 32, 5000
    sweep = {}
    steady = {}   # 另存末段损失中位数和过线后的回升记录。
    for alpha in [0.0, 0.5, 1.0, 1.5, 2.0]:
        s = make_powerlaw_spectrum(d, alpha)
        row = {}
        row_steady = {}
        for name, mk in [
            ("SGD", lambda: SGD(lr=0.9 / s.max() ** 2)),
            ("Adam", lambda: Adam(lr=0.01)),
            ("Muon", lambda: Muon(d, d, lr=0.01, momentum=0.95)),
        ]:
            opt = mk()
            X = rng.standard_normal((d, d)) * 0.5
            hit = None
            losses = []
            for t in range(T):
                # 按半平方残差求梯度，阈值则沿用完整平方残差的口径。
                G = (s[:, None] ** 2) * X
                X = opt.step(X, G)
                loss = float(np.sum((s[:, None] * X) ** 2))
                losses.append(loss)
                if hit is None and loss < 1e-6:
                    hit = t + 1  # 只记首次过线。
            row[name] = hit
            if name in ("Adam", "Muon"):
                row_steady[name] = {
                    "last500_med_loss": float(np.median(losses[-500:])),
                    "rebound_after_hit": bool(hit is not None and max(losses[hit - 1:]) >= 1e-6),
                }
        sweep[str(alpha)] = row
        steady[str(alpha)] = row_steady
        print(f"    steady: " + "  ".join(
            f"{k}: med={v['last500_med_loss']:.2e} rebound={v['rebound_after_hit']}"
            for k, v in row_steady.items()))
    RESULTS["illcond_sweep"] = sweep
    RESULTS["illcond_steady"] = steady
    print("[d] steps-to-1e-6:")
    for a, row in sweep.items():
        print(f"    alpha={a:>4s}: " + "  ".join(
            f"{k}={('>' + str(T)) if v is None else v}" for k, v in row.items()))


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    experiment_lowrank_structured()
    experiment_quadratic_rotated()
    experiment_newtonschulz()
    experiment_illconditioning_sweep()
    with open("results/muon_synthetic.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print("\nsaved -> results/muon_synthetic.json")
