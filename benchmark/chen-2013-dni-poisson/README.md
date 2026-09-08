# Chen–Hillman–Rüter DNI Poisson：原论文解析解收敛对比

本目录在同一标量 Poisson 问题上比较 DNI（NIRKPM）、NSRKPM、NSRKPMDEV 和
完整二阶刚度泰勒法（NITI-SO）在均布与非均布节点上的渐近收敛行为。NITI 实现仍可通过
`--methods NITI` 单独运行，但不在默认四方法对比中。

论文：Chen, Hillman & Rüter, *International Journal for Numerical Methods in
Engineering* 95 (2013) 387–418, DOI: `10.1002/nme.4512`。

## 离散设置

- 区域：`[-1,1] x [-1,1]`
- 精确解：`u = sin(pi*x) sin(pi*y)/(2*pi^2)`
- 方程：`-laplacian(u) = sin(pi*x) sin(pi*y)`
- 边界条件：整个边界上的齐次 Dirichlet 条件 `u=0`
- 规则网格：`6x6, 11x11, 21x21, 41x41`
- 线性 RK 基：`[1,x,y]`
- 二维张量积三次 B-spline 核，`support/h = 1.75`
- 默认影响域：`|x-x_I| <= a_x` 且 `|y-y_I| <= a_y` 的轴对齐正方形
- 无 ghost 节点；NIRKPM 不稳定化；NITI 对刚度被积函数做完整一阶泰勒展开，
  仅保留面积基项及节点域一阶矩对应的两个对称交叉项；NSRKPM 在此基础上再加入
  二阶矩 Hessian–Hessian 项；NITI-SO 则对刚度被积函数作完整二阶展开，同时
  包含 `B_,ab` 两端项和 `B_,a/B_,b` 乘积项
- DNI midpoint 面积：内部 `h^2`，边界 `h^2/2`，角点 `h^2/4`
- RK 离散矩使用统一粒子体积 `h^2`；边界截断面积只用于 DNI 积分
- 非均布网格：论文参数 `beta=0.2`；先独立随机扰动 `6x6` 粗网格内部节点的
  x/y 坐标，再对同一不规则几何做嵌套中点细化，随机种子默认为 `0`。
- 本质边界：按论文弱式使用拉格朗日乘子约束重构边界值；罚函数和直接系数消元
  仍可作为对照。
- 载荷积分：默认在每个背景单元使用独立 `8x8` Gauss 积分，四种刚度方法共用同一
  右端项，避免刚度与载荷积分误差偶然抵消；`--load-integration nodal` 可复现纯节点载荷。
- 误差：相对 L2 范数和相对梯度 H1 半范数，同时在 CSV 中保留绝对误差
- 误差积分：每个背景网格小方格使用独立的 `8x8` Gauss 积分；最细网格默认再用 `10x10` 校验

## 运行

```bash
python3 benchmark/chen-2013-dni-poisson/chen_2013_dni_poisson.py
python3 benchmark/chen-2013-dni-poisson/plot_convergence.py
python3 benchmark/chen-2013-dni-poisson/plot_node_discretizations.py
python3 benchmark/chen-2013-dni-poisson/analyze_stiffness_operator_accuracy.py
python3 benchmark/chen-2013-dni-poisson/plot_stiffness_operator_accuracy.py
python3 benchmark/chen-2013-dni-poisson/plot_gauss_integration_schematic.py
```

### TeX 整体误差关系验证

`verify_global_error_relationship.py` 专门验证
`e_u \approx K^{-1}(\delta f-\delta K u)`、误差相关系数以及节点载荷/Gauss
载荷下的解误差排序。它把 TeX 中 `[0,1]^2` 上的
`u=exp(5x+3y)` 仿射映射到程序网格，并对 NIRKPM、NSRKPM、NITI-SO 使用同一
Gauss 刚度/载荷参考系统和同一拉格朗日乘子边界约束：

```bash
python3 benchmark/chen-2013-dni-poisson/verify_global_error_relationship.py
```

逐项数据、自动判定和中文结论分别写入
`results_global_error_relationship/global_error_relationship.csv`、
`summary.json` 和 `SUMMARY_ZH.md`。验证同时报告一阶扰动近似和
`e=(K+\delta K)^{-1}(\delta f-\delta K u)` 的有限扰动精确恒等式，避免把
Frobenius 刚度误差直接等同于解相关的算子作用误差。

### NIRKPM 精度最低的四方法收敛对比

解析解 `u=exp(0.37*x+0.23*y)` 在均布节点、`support/h=2.5`、四方法共用
Gauss 载荷的设置下，使 NIRKPM 在全部四级网格上的相对 L2/H1 误差均为最大，
且拟合收敛率最低。复算与绘图命令为：

```bash
python3 benchmark/chen-2013-dni-poisson/chen_2013_dni_poisson.py \
  --grid-sizes 6 11 21 41 --mesh-type uniform --support-factor 2.5 \
  --load-integration gauss --load-gauss-order 8 \
  --boundary-enforcement lagrange \
  --output-dir benchmark/chen-2013-dni-poisson/results_four_methods_exponential_uniform_gauss_support_2p5

python3 benchmark/chen-2013-dni-poisson/plot_convergence.py \
  --input benchmark/chen-2013-dni-poisson/results_four_methods_exponential_uniform_gauss_support_2p5/convergence.csv \
  --output benchmark/chen-2013-dni-poisson/png_four_methods_exponential_uniform_gauss_support_2p5/relative_error_convergence.png
```

数值表和中文结论见
`results_four_methods_exponential_uniform_gauss_support_2p5/SUMMARY_ZH.md`。

默认拉格朗日乘子结果写入
`results_four_methods_chen2013_nonuniform/convergence.csv` 和
`results_four_methods_chen2013_nonuniform/run_parameters.json`；L2/H1 左右排列的
log-log 图写入
`png_four_methods_chen2013_nonuniform/relative_error_convergence.png`。
四套嵌套非均布网格的节点离散示意图写入同一目录下的
`four_nested_nonuniform_node_discretizations.png`。

## 指数解的四方法收敛结果

`6x6, 11x11, 21x21, 41x41` 的整体拟合收敛阶次如下。非均布结果使用
`beta=0.2, seed=0` 的同一粗网格嵌套细化；横坐标为每级实际最大相邻节点距离。

| 方法 | 均布 L2 | 均布 H1 | 非均布 L2 | 非均布 H1 |
| --- | ---: | ---: | ---: | ---: |
| NIRKPM | 1.8704 | 0.8539 | 0.9719 | -0.0984 |
| NSRKPM | 1.8923 | 1.3142 | 1.2145 | 0.4319 |
| NSRKPMDEV | 1.8923 | 1.3142 | 1.2145 | 0.4319 |
| NITI-SO | 2.0165 | 1.3770 | 1.0147 | 0.1050 |

均布网格上四种方法的 L2 均接近二阶；NITI-SO 的 L2 恢复到 `2.0165` 阶，且
L2/H1 误差均为四种方法中最低。非均布网格上，NSRKPM/NSRKPMDEV 的 L2 与 H1 阶次最高；
NIRKPM 的 H1 误差在最后两段增大，整体拟合阶次为负。最细非均布网格上，
NSRKPM/NSRKPMDEV 的相对 L2/H1 误差最低，分别为 `4.6643e-4` 和 `2.7991e-2`。
NSRKPM 与 NSRKPMDEV 在标量 Poisson 问题中严格相同。

### 为什么不再使用纯节点载荷作为默认对比

原实现对刚度和载荷都使用零阶节点积分。在当前指数源项下，NIRKPM 的两类积分误差
恰好反向抵消，使最细均布网格的 L2 误差表观上低于 NITI-SO。这不代表 NIRKPM
的刚度积分更准确。将四种方法统一为独立 Gauss 载荷后，最细均布网格上 NITI-SO
的 L2/H1 为 `2.1649e-5/9.1204e-4`，明显优于 NIRKPM 的
`4.3219e-5/3.9731e-3`。`8x8` 与 `10x10` Gauss 载荷向量的相对差仅
`6.91e-7`（`41x41` 均布网格）。

### 仅 NITI-SO 使用二阶 Taylor 载荷的对照

使用 `--load-integration niti-so-taylor` 时，NITI-SO 对完整载荷被积函数
`shape*source` 作二阶 Taylor 展开，其他三种方法仍使用零阶节点载荷。

| 方法 | 均布 L2 | 均布 H1 | 非均布 L2 | 非均布 H1 |
| --- | ---: | ---: | ---: | ---: |
| NIRKPM | 1.9325 | 0.9479 | 0.9395 | -0.1158 |
| NSRKPM | 1.8789 | 1.3653 | 1.2781 | 0.4578 |
| NSRKPMDEV | 1.8789 | 1.3653 | 1.2781 | 0.4578 |
| NITI-SO | 1.9796 | 1.3774 | 1.0395 | 0.1124 |

均布 `41x41` 网格上，NITI-SO 的相对 L2/H1 误差为
`2.6400e-5/9.4329e-4`；非均布 `41x41` 网格上为
`7.6968e-4/5.2909e-2`。该混合策略是指定的方法组合对照，不是四种刚度方法
共用同一右端项的单变量公平比较。

### 均布网格、统一节点载荷的 support 扫描

使用 Chen 2013 解析解，四种方法统一使用零阶节点载荷，分别计算
`support/h = 1.5, 1.75, 2.0, 2.5`：

| support/h | NIRKPM L2/H1 | NSRKPM L2/H1 | NSRKPMDEV L2/H1 | NITI-SO L2/H1 |
| ---: | ---: | ---: | ---: | ---: |
| 1.5 | 2.1193 / 1.3741 | 1.6916 / 1.4404 | 1.6916 / 1.4404 | 1.8179 / 1.4165 |
| 1.75 | 2.1287 / 1.6892 | 1.8627 / 1.6865 | 1.8627 / 1.6865 | 1.9797 / 1.4861 |
| 2.0 | 3.5687 / 2.3724 | 1.8944 / 1.8972 | 1.8944 / 1.8972 | 1.8949 / 1.9021 |
| 2.5 | 1.6077 / 0.6607 | 1.8786 / 1.2583 | 1.8786 / 1.2583 | 1.8923 / 1.0945 |

`support/h=2.0` 下 NIRKPM 对此正弦模态出现明显超收敛；这是均匀网格、节点载荷、
核支域与单一 Fourier 模态共同造成的特殊误差抵消，不应解释为 NIRKPM 的一般阶次。
`support/h=2.5` 下 NIRKPM 的 H1 收敛显著恶化。NSRKPM 与 NSRKPMDEV 在本标量
Poisson 问题中完全重合。

## 原始刚度矩阵积分/算子精度测试

`analyze_stiffness_operator_accuracy.py` 在不施加罚函数、拉格朗日乘子或自由度
消元的条件下，使用同一个 RKPM 对象的节点、support、形函数梯度和 Hessian，
比较 NIRKPM、NITI-SO、NSRKPM、NSRKPMDEV 的原始区域矩阵。默认使用上述
`beta=0.2, seed=0` 嵌套非均布网格。普通
Galerkin 参考矩阵采用背景单元上的
`6x6, 8x8, 10x10, 12x12` Gauss 积分，最高阶矩阵作为 `K_ref_raw`。

测试输出位于 `results_stiffness_operator_accuracy_nonuniform/`：

- `operator_accuracy.csv`：全矩阵、内部块、边界相关块以及稳定化幅值；
- `energy_form_accuracy.csv`：三种光滑模态的能量型相对误差；
- `summary.json`：参数、参考积分收敛性和自动判断；
- `matrices/grid_*`：各级网格的原始参考、NIRKPM、NITI-SO 完整二阶修正、
  NS 稳定化及完整矩阵。

对应图位于 `png_stiffness_operator_accuracy_nonuniform/`。这里的 NIRKPM 指标可解释为
积分误差；NSRKPM/NSRKPMDEV 指标是相对普通 Galerkin 参考算子的偏差，因为稳定项
本身不属于参考弱式。

全矩阵 Frobenius 偏差的四级拟合阶次为 NIRKPM `-0.1222`、NITI-SO
`-0.3342`、NSRKPM/NSRKPMDEV `-0.3025`，说明固定相对扰动形态下的局部算子偏差
不随细化消失。对三个光滑模态的能量型积分误差则持续下降：

| 光滑模态 | NIRKPM | NITI-SO | NSRKPM/NSRKPMDEV |
| --- | ---: | ---: | ---: |
| `sin(pi*x)sin(pi*y)` | 2.0535 | 1.7673 | 1.8355 |
| `sin(2pi*x)sin(pi*y)` | 2.0006 | 1.8571 | 1.8744 |
| `sin(pi*x)sin(2pi*y)` | 2.0620 | 2.0533 | 2.0136 |

表中为能量型相对误差的拟合收敛阶次。最细网格上，论文解对应第一模态的误差为
NIRKPM `1.3817e-3`、NITI-SO `8.1779e-3`、NSRKPM/NSRKPMDEV `1.2637e-2`。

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
