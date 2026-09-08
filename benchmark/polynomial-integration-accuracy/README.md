# 多项式积分精度独立测试

本目录比较三种节点积分公式的内禀积分精度：

- `NIRKPM`：积分点直接积分；
- `NSRKPM(NIBT)`：对标量代理量 `B` 作一阶泰勒展开后完整相乘；
- `NITI-SO`：直接对整体被积函数 `B²` 作完整二阶泰勒展开。

测试严格使用解析二次多项式及其解析导数，不使用 RKPM/有限元形函数、PDE、
边界条件、刚度矩阵组装、隐式梯度或数值微分。A–D 四个算例分别检查线性精确性、
二阶项增强、二阶项抵消和纯曲率贡献。

运行：

```bash
python3 benchmark/polynomial-integration-accuracy/run_polynomial_integration_accuracy.py
python3 -m unittest benchmark/polynomial-integration-accuracy/test_polynomial_integration_accuracy.py
```

默认测试 `h = 0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125`，结果写入
`results/integration_accuracy.csv`、`results/summary.json` 和 `results/plots/`。

只包含算例 B、C 的整理结果位于 `results/cases_BC/`，包括独立 CSV、JSON、中文
结果报告，以及每个子图均带独立图例的误差和二阶贡献对比图。

理论绝对误差阶次为：

| 算例 | NIRKPM | NSRKPM(NIBT) | NITI-SO |
|---|---:|---:|---:|
| A | 4 | 机器精度 | 机器精度 |
| B | 4 | 4 | 6 |
| C | 6 | 4 | 6 |
| D | 4 | 4 | 6 |
