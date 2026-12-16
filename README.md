# Muon 课程作业仿真

合成和 Fashion-MNIST 实验都把输入除以最大奇异值加上 `1e-7`，然后做五步 Newton–Schulz。Jordan 的版本在同一步用的是 Frobenius 范数。

## 读取结果

报告使用 `results/` 里的现成 JSON。`_extract_synthetic.py` 可以摘取合成实验的汇总数字，`muon_plotting.py` 可凭已有 JSON 生成两张图。

轴对齐实验只统计首次过阈值的步数，过线后损失可能反弹。旋转实验的各方法共用目标，初值分别抽取。低秩恢复在第 1 步及第 10、20、30……步保留损失，无噪声对照则每步都检查是否过阈值。

Fashion-MNIST 的两组 Muon 结果来自带清梯度缺陷的原脚本。备用 AdamW 参数未注册到优化器的 `param_groups`，所以 `opt.zero_grad()` 会漏清该部分梯度。Muon 组受影响的是偏置，Muon-Hybrid 组还包括输出层权重。用这份工作做后续对照时，可以在前向传播前改用 `model.zero_grad(set_to_none=True)`，并用新结果文件记录该版本。`muon_mnist.py` 默认会跳过旧结果中已有三个种子的配置。

## 运行

在本目录使用 Python 3.10 及以上版本。合成实验需要 NumPy，绘图需要 Matplotlib，Fashion-MNIST 需要 PyTorch 和 torchvision。

```bash
python muon_synthetic.py
python muon_1d_floor.py
python muon_mnist.py
python muon_plotting.py
```

前三条运行实验，最后一条只读数据绘图。标量多项式的谱带、四周期和对齐度可用 `_review_check.py` 或 `_verify_theory.py` 核对。
