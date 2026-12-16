# 在一维多项式上检查报告里的几个数值。
import numpy as np

a, b, c = 3.4445, -4.7750, 2.0315
p = lambda s: a*s + b*s**3 + c*s**5
dp = lambda s: a + 3*b*s**2 + 5*c*s**4

# 从 0.7 开始，丢掉前 2000 步再记录连续四个点。
s = 0.7
for _ in range(2000):
    s = p(s)
orbit = [p(s)]
for _ in range(3):
    orbit.append(p(orbit[-1]))
print("4-cycle (report: 0.681919, 1.134268, 0.752916, 1.046907):")
print("  ", [f"{x:.6f}" for x in orbit])
mult = abs(np.prod([dp(x) for x in orbit]))
print("multiplier (report 0.143):", f"{mult:.4f}")
print("cycle residual |p(s4)-s0|:", abs(p(orbit[3]) - orbit[0]))

# 分别用两个初值求 p(s) = s 的正根。
for guess in [0.5, 1.2]:
    x = guess
    for _ in range(100):
        x = x - (p(x) - x)/(dp(x) - 1)  # 对 p(s) - s 做 Newton 迭代。
    print(f"fixed point near {guess}: {x:.4f}, |p'| = {abs(dp(x)):.3f}")

# p 的临界点，以及右端点经过一次迭代后的值。
crit = np.roots([10.1575, 0, -14.325, 0, 3.4445])  # p 的导数，按 s 的降幂排列。
crit = np.sort([r.real for r in crit if abs(r.imag) < 1e-12 and r.real > 0])
print("critical points (report 0.5545, 1.0501):", [f"{x:.4f}" for x in crit])
sm = crit[0]
print("p(sigma_m) (report ~1.2024):", f"{p(sm):.5f}")
print("p(1.2025) (report ~0.947):", f"{p(1.2025):.5f}")

# 用网格查看区间 [0.0052, 1] 上的五步输出范围。
def p5(x):
    for _ in range(5):
        x = p(x)
    return x
grid = np.linspace(5.2e-3, 1.0, 2_000_001)
vals = p5(grid)
print("p^5([5.2e-3,1]) range (report [0.6818,1.1344]):",
      f"[{vals.min():.4f}, {vals.max():.4f}]")
print("argmin sigma:", f"{grid[np.argmin(vals)]:.4f}", " argmax sigma:", f"{grid[np.argmax(vals)]:.4f}")
print("p^5(1) (report 0.6964):", f"{p5(1.0):.4f}")

# 找小初值分支上五步输出为 0.681 的位置。
lo, hi = 1e-6, 5.2e-3
for _ in range(200):
    mid = 0.5*(lo+hi)
    if p5(mid) < 0.681: lo = mid
    else: hi = mid
print("sigma* (report 1.50e-3):", f"{0.5*(lo+hi):.3e}")

# 扫描低端的窄峰，并检查它是否达到全区间最大值。
g2 = np.linspace(1e-6, 1.0, 2_000_001)
v2 = p5(g2)
mask = (g2 < 5.2e-3) & (v2 > 1.1343)
if mask.any():
    idx = np.where(mask)[0]
    print("resonance interval (report [3.15e-3, 5.19e-3]):",
          f"[{g2[idx[0]]:.3e}, {g2[idx[-1]]:.3e}]")
print("global sup p^5 over (0,1] (report 1.202):", f"{v2.max():.4f}",
      "at sigma:", f"{g2[np.argmax(v2)]:.2e}")
print("p^5(1e-4) (report ~0.05):", f"{p5(1e-4):.3f}")

# 也扫一下迭代 12 步时，低端峰值大致出现在何处。
def pk(x, k):
    for _ in range(k):
        x = p(x)
    return x
g3 = np.linspace(1e-12, 1e-2, 2_000_001)
v3 = pk(g3, 12)
print("k=12 resonance sigma (report ~7.1e-7):",
      f"{g3[np.argmax(v3)]:.2e}", " peak:", f"{v3.max():.4f}")

# 比较 1 个大奇异值与 1023 个小奇异值对加权对齐度的贡献。
d = 1e-3
align = (p5(1.0) + 1023*d*p5(d)) / (1 + 1023*d)
print("alignment counterexample (report 0.58):", f"{align:.3f}")
print("slow-tail p^5(delta)/delta <= 3.4445^5:", f"{p5(d)/d:.1f}", "vs", f"{a**5:.1f}")

# 经典三次式从 1.1 出发时，一步落回 (0, 1)。
pcl = lambda s: 1.5*s - 0.5*s**3
print("classical p(1.1) (claim <1):", f"{pcl(1.1):.4f}")
