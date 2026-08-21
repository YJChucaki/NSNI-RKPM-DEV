# Chen–Hillman–Rüter 2013：均布节点 DNI Poisson 算例

本目录在同一标量 Poisson 问题上比较 DNI（NIRKPM）、NSRKPM 和
NSRKPMDEV 的均布节点渐近收敛行为。

论文：Chen, Hillman & Rüter, *International Journal for Numerical Methods in
Engineering* 95 (2013) 387–418, DOI: `10.1002/nme.4512`。

## 离散设置

- 区域：`[-1,1] x [-1,1]`
- 方程：`-laplacian(u) = sin(pi*x) sin(pi*y)`
- 精确解：`u = sin(pi*x) sin(pi*y)/(2*pi^2)`
- 规则网格：`6x6, 11x11, 21x21, 41x41`
- 线性 RK 基：`[1,x,y]`
- 二维张量积三次 B-spline 核，`support/h = 1.75`
- 默认影响域：`|x-x_I| <= a_x` 且 `|y-y_I| <= a_y` 的轴对齐正方形
- 无 ghost 节点；NIRKPM 不稳定化，NSRKPM 使用真实 RKPM Hessian 和节点域
  一、二阶矩加入显式 NSNI 泰勒修正
- DNI midpoint 面积：内部 `h^2`，边界 `h^2/2`，角点 `h^2/4`
- RK 离散矩使用统一粒子体积 `h^2`；边界截断面积只用于 DNI 积分
- 本质边界：在边界节点处通过罚函数约束重构值 `Psi q = 0`，默认
  `alpha = 10^4`；拉格朗日乘子仍可用 `--boundary-enforcement lagrange`
  作为对照
- 误差：相对 L2 范数和相对梯度 H1 半范数，同时在 CSV 中保留绝对误差
- 误差积分：每个背景网格小方格使用独立的 `8x8` Gauss 积分；最细网格默认再用 `10x10` 校验

## 运行

```bash
python3 chen-2013-dni-poisson/chen_2013_dni_poisson.py
python3 chen-2013-dni-poisson/plot_convergence.py
python3 chen-2013-dni-poisson/plot_node_discretizations.py
python3 chen-2013-dni-poisson/analyze_stiffness_operator_accuracy.py
python3 chen-2013-dni-poisson/plot_stiffness_operator_accuracy.py
python3 chen-2013-dni-poisson/plot_gauss_integration_schematic.py
```

默认罚函数结果写入
`results_three_methods_square_support_penalty/convergence.csv` 和
`results_three_methods_square_support_penalty/run_parameters.json`；L2/H1 左右排列的
log-log 图写入
`png_three_methods_square_support_penalty/relative_error_convergence.png`。
四套均布网格的节点离散示意图写入同一目录下的
`four_uniform_node_discretizations.png`；图中隐藏坐标轴，所有节点统一显示为黑色。

## 原始刚度矩阵积分/算子精度测试

`analyze_stiffness_operator_accuracy.py` 在不施加罚函数、拉格朗日乘子或自由度
消元的条件下，使用同一个 RKPM 对象的节点、support、形函数梯度和 Hessian，
比较原始区域矩阵。普通 Galerkin 参考矩阵采用背景单元上的
`6x6, 8x8, 10x10, 12x12` Gauss 积分，最高阶矩阵作为 `K_ref_raw`。

测试输出位于 `results_stiffness_operator_accuracy_square/`：

- `operator_accuracy.csv`：全矩阵、内部块、边界相关块以及稳定化幅值；
- `energy_form_accuracy.csv`：三种光滑模态的能量型相对误差；
- `summary.json`：参数、参考积分收敛性和自动判断；
- `matrices/grid_*`：各级网格的原始参考、NIRKPM、稳定化及完整矩阵。

对应图位于 `png_stiffness_operator_accuracy_square/`。这里的 NIRKPM 指标可解释为
积分误差；NSRKPM/NSRKPMDEV 指标是相对普通 Galerkin 参考算子的偏差，因为稳定项
本身不属于参考弱式。

`plot_gauss_integration_schematic.py` 另外绘制节点 midpoint/Voronoi 域与实际背景
积分单元的区别，并放大显示每个背景单元内的 `10x10` Gauss-Legendre 积分点。

## 标量问题中的 NSRKPMDEV

弹性 NSRKPMDEV 的定义是只对本构矩阵的偏差部分做泰勒稳定化，而 NSRKPM 对
完整本构矩阵稳定化。当前算例是标量各向同性 Poisson 扩散方程，只有一个标量
扩散系数，没有体积/偏差材料分裂。因此这里的 NSRKPMDEV 与 NSRKPM 数学上
完全相同，两条曲线应严格重合；程序和图例均显式记录了这一点，没有人为构造
一个不同的“DEV”标量算子。

论文报告的拟合阶次为 `L2 = 2.01`、`H1 = 1.06`。本实现优先检查渐近阶次，
不通过修改算法强行拟合论文数值。

## 原圆形影响域结果

使用当前工程的圆形径向核，四级拟合结果为 `L2 = 1.953778`、
`H1 = 1.475176`。L2 已表现为约二阶；H1 的相邻阶次为
`1.7740, 1.4584, 1.1987`，随加密持续趋近一阶，但四点整体拟合仍高于论文的
`1.06`。最细网格 8x8 与 10x10 误差积分的相对差异分别为
`5.31e-6` 和 `2.14e-3`，因此该差异不是低阶误差后处理造成的。

一个关键实现细节是：RK 离散矩中的粒子体积必须保持统一 `h^2`。若错误地把
边界 DNI 半面积和角点四分之一面积同时用于 RK 离散矩，H1 误差会发生停滞。

## 原 DNI 方形影响域结果

张量积核四级网格的拟合结果为 `L2 = 2.128737`、`H1 = 1.689217`。
逐段 L2 阶次为 `2.3152, 2.0722, 2.0177`，最细一段已经非常接近论文报告的
`2.01`；逐段 H1 阶次为 `2.1502, 1.6489, 1.2820`，随网格加密向一阶下降。
最细网格 8x8 与 10x10 误差积分的相对差异分别为 `7.46e-5` 和
`1.33e-3`。

原圆形径向核仍可通过
`--kernel existing-radial --output-dir results_radial_support` 运行，方形影响域结果
不会因此被覆盖。
