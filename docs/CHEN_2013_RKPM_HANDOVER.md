# Chen–Hillman–Rüter 2013 RKPM 工作交接

更新时间：2026-08-21

## 1. 交接范围

本轮工作的主线是在现有 RKPM/NSNI 代码基础上完成以下内容：

1. 为二维 RKPM 增加可选的张量积三次 B-spline 核，即轴对齐方形影响域；
2. 建立完备二次、三次多项式制造解算例并比较 NIRKPM、NSRKPM、NSRKPMDEV；
3. 建立 Chen–Hillman–Rüter 2013 均布节点标量 Poisson 算例；
4. 在方形影响域、无 ghost 节点条件下比较三种方法的相对 L2/H1 误差收敛；
5. 将该算例默认本质边界处理改为罚函数法，同时保留拉格朗日乘子选项；
6. 对三种方法的原始区域刚度矩阵做独立高阶 Gauss 参考积分测试；
7. 生成收敛图、节点离散图、高阶 Gauss 积分示意图和完整数值数据。

本文件重点交接 `benchmark/chen-2013-dni-poisson/`，并在末尾记录与其直接相关的
`benchmark/sin-cos/` 和 `benchmark/complete-polynomial/` 改动。

## 2. 当前算例定义

区域和控制方程为

```text
Omega = [-1,1] x [-1,1]
-Laplacian(u) = sin(pi*x) sin(pi*y)
u = 0 on boundary(Omega)
```

解析解及梯度：

```text
u(x,y) = sin(pi*x) sin(pi*y) / (2*pi^2)

u_x = cos(pi*x) sin(pi*y) / (2*pi)
u_y = sin(pi*x) cos(pi*y) / (2*pi)
```

解析范数：

```text
||u||_L2       = 1/(2*pi^2)
|u|_H1         = 1/(sqrt(2)*pi)
```

默认离散设置：

- 网格：`6x6, 11x11, 21x21, 41x41`；
- 节点间距：`h=0.4, 0.2, 0.1, 0.05`；
- RK 基：线性完备基 `[1,x,y]`；
- 核：二维张量积三次 B-spline；
- 影响域：轴对齐正方形，`a_x=a_y=1.75h`；
- ghost 节点：不使用；
- RK 粒子体积：所有节点均保持 `h^2`；
- DNI 节点域面积：内部 `h^2`、边界 `h^2/2`、角点 `h^2/4`；
- 默认边界处理：重构边界约束的罚函数法，`alpha=1e4`；
- 误差：相对 L2 和仅含梯度的相对 H1 半范数；
- 误差后处理：背景小方格内 `8x8` Gauss，最细网格用 `10x10` 复核。

关键实现约束：边界半面积/四分之一面积只能作为节点积分权重，不能写入 RK
离散矩的粒子体积，否则边界形函数和 H1 结果会发生明显偏差。

## 3. 核函数与影响域

一维三次 B-spline 为

```text
w(q) = 2/3 - 4q^2 + 4q^3,                    0 <= q <= 1/2
     = 4/3 - 4q + 4q^2 - (4/3)q^3,          1/2 < q <= 1
     = 0,                                    q > 1
```

方形影响域使用张量积核：

```text
W_I(x,y) = w(|x-x_I|/a_x) w(|y-y_I|/a_y)
```

支撑条件为 `|x-x_I|<=a_x` 且 `|y-y_I|<=a_y`。

圆形影响域使用径向核：

```text
r_I = sqrt((x-x_I)^2 + (y-y_I)^2)
W_I(x,y) = w(r_I/a)
```

支撑条件为 `r_I<=a`。

全局 RKPM 类仍默认 `Kernel_geometry='radial'`，只有显式传入
`Kernel_geometry='tensor-product'` 才启用方形影响域，避免影响旧算例。

## 4. 主要文件

### 4.1 Chen 标量 Poisson 算例

- `benchmark/chen-2013-dni-poisson/chen_2013_dni_poisson.py`
  - 三种方法的求解和误差计算；
  - 方形张量积核；
  - midpoint 节点域面积及一、二阶矩；
  - 罚函数/拉格朗日乘子边界处理；
  - 暴露 `base_stiffness` 和 `stabilization_stiffness`；
  - `NSRKPM = base + stabilization`。
- `benchmark/chen-2013-dni-poisson/analyze_stiffness_operator_accuracy.py`
  - 不施加任何边界条件时比较原始区域刚度矩阵；
  - 使用同一个 RKPM 对象提供节点、support、梯度和 Hessian；
  - 组装 `6x6, 8x8, 10x10, 12x12` Gauss 参考矩阵；
  - 输出全矩阵、内部块、边界相关块和光滑模态能量误差；
  - 保存各级原始稀疏矩阵。
- `benchmark/chen-2013-dni-poisson/plot_convergence.py`
  - 三种方法相对 L2/H1 收敛图。
- `benchmark/chen-2013-dni-poisson/plot_stiffness_operator_accuracy.py`
  - Frobenius 算子偏差和稳定化幅值图。
- `benchmark/chen-2013-dni-poisson/plot_node_discretizations.py`
  - 四级均布节点图；隐藏坐标轴，节点统一为黑色。
- `benchmark/chen-2013-dni-poisson/plot_gauss_integration_schematic.py`
  - 区分 midpoint/Voronoi 节点域和实际背景积分单元；
  - 放大显示单个背景单元内的 `10x10` Gauss 点。
- `benchmark/chen-2013-dni-poisson/test_chen_2013_dni_poisson.py`
  - 节点域面积、核支撑、梯度一致性、罚函数、刚度分解和参考积分测试。
- `benchmark/chen-2013-dni-poisson/README.md`
  - 算例入口和简要说明。

### 4.2 公共 RKPM 改动

- `src/approximation/meshfree/nsrkpmdev.py`
  - 新增 `Kernel_geometry='radial'|'tensor-product'`；
  - 方形核包含解析的一阶、二阶导数；
  - support 搜索半径对方形核使用包围圆，再按核值过滤；
  - H1 默认报告梯度半范数相对误差，原完整 H1 仍单独保留。
- `src/approximation/meshfree/variants.py`
  - 透传 `Kernel_geometry`，默认仍为 `radial`。

### 4.3 完备多项式算例

- `benchmark/complete-polynomial/nsrkpm_run_complete_polynomial.py`
- `benchmark/complete-polynomial/run_tensor_product_polynomial_convergence.py`
- `benchmark/complete-polynomial/plot_complete_polynomial_convergence.py`
- `benchmark/complete-polynomial/plot_complete_polynomial_l2_h1_convergence.py`
- `benchmark/complete-polynomial/plot_tensor_product_polynomial_convergence.py`

其中 `run_tensor_product_polynomial_convergence.py` 比较二次、三次完备多项式解析解，
采用方形影响域、`a/h=1.75`、均布节点、直接边界和无 ghost 节点。

## 5. 标量 Poisson 中三种方法的含义

NIRKPM 的原始刚度为

```text
K_NI = sum_A V_A grad(Psi_A) grad(Psi_A)^T
```

NSRKPM 在此基础上加入由真实 RKPM Hessian 和节点域一、二阶矩形成的显式 Taylor
稳定项：

```text
K_NS = K_NI + K_stab
```

弹性问题中，NSRKPM 对完整材料矩阵稳定化，NSRKPMDEV 只稳定偏差部分。但标量
Poisson 只有单一扩散系数，不存在体积/偏差材料分解。因此本算例中明确采用：

```text
K_NSRKPMDEV == K_NSRKPM
```

两条曲线严格重合是预期结果，不应人为构造不同的标量 DEV 算子。若要研究
NSRKPM 与 NSRKPMDEV 的真实差异，应回到二维/三维弹性问题。

## 6. 运行命令

建议从仓库根目录运行。若 Matplotlib 报用户配置目录不可写，可先设置：

```bash
export MPLCONFIGDIR=/tmp/matplotlib-rkpm
```

### 6.1 罚函数边界下的解误差收敛

```bash
python3 benchmark/chen-2013-dni-poisson/chen_2013_dni_poisson.py
python3 benchmark/chen-2013-dni-poisson/plot_convergence.py
```

拉格朗日乘子对照：

```bash
python3 benchmark/chen-2013-dni-poisson/chen_2013_dni_poisson.py \
  --boundary-enforcement lagrange \
  --output-dir benchmark/chen-2013-dni-poisson/results_three_methods_square_support
```

罚参数扫描可用：

```bash
python3 benchmark/chen-2013-dni-poisson/chen_2013_dni_poisson.py \
  --penalty-factor 1e5 \
  --output-dir benchmark/chen-2013-dni-poisson/results_penalty_1e5
```

### 6.2 原始刚度矩阵积分/算子精度

```bash
python3 benchmark/chen-2013-dni-poisson/analyze_stiffness_operator_accuracy.py
python3 benchmark/chen-2013-dni-poisson/plot_stiffness_operator_accuracy.py
```

该测试不要调用 `solve()`，也不要向参考矩阵添加罚函数项。比较对象必须是施加
本质边界条件以前的原始区域矩阵。

### 6.3 示意图

```bash
python3 benchmark/chen-2013-dni-poisson/plot_node_discretizations.py
python3 benchmark/chen-2013-dni-poisson/plot_gauss_integration_schematic.py
```

### 6.4 完备多项式

```bash
python3 benchmark/complete-polynomial/run_tensor_product_polynomial_convergence.py
python3 benchmark/complete-polynomial/plot_tensor_product_polynomial_convergence.py
```

## 7. 已确认的解误差结果

### 7.1 方形影响域、罚函数边界，`alpha=1e4`

四级网格整体拟合阶次：

| 方法 | 相对 L2 阶 | 相对梯度 H1 阶 |
|---|---:|---:|
| NIRKPM | 2.126506 | 1.689232 |
| NSRKPM | 1.863566 | 1.686443 |
| NSRKPMDEV | 1.863566 | 1.686443 |

最细 `41x41` 网格：

| 方法 | 相对 L2 | 相对梯度 H1 |
|---|---:|---:|
| NIRKPM | 1.945991e-3 | 5.504907e-3 |
| NSRKPM | 4.453279e-3 | 6.794474e-3 |
| NSRKPMDEV | 4.453279e-3 | 6.794474e-3 |

最细网格罚函数边界重构误差约 `7.94e-7`。由于 `alpha=1e4` 已较大，罚函数与
拉格朗日乘子结果非常接近。

### 7.2 原 DNI 方形影响域、拉格朗日乘子

```text
L2 fitted rate = 2.128737
H1 fitted rate = 1.689217
```

NIRKPM 的逐段 L2 阶次为 `2.3152, 2.0722, 2.0177`，最细段接近论文报告的
`2.01`。逐段 H1 阶次为 `2.1502, 1.6489, 1.2820`，仍在向一阶下降，但四点
整体拟合高于论文的 `1.06`。

### 7.3 圆形径向核历史对照

```text
L2 fitted rate = 1.953778
H1 fitted rate = 1.475176
```

这些历史结果保留在 `benchmark/chen-2013-dni-poisson/results/`，方形结果保留在
`results_square_support/`。

## 8. 原始刚度矩阵精度测试结果

参考矩阵定义为相同 RK 梯度下的普通 Galerkin 算子：

```text
K_ref = integral_Omega grad(Psi) grad(Psi)^T dOmega
```

它不包含 NS 稳定项，也不包含罚函数或其他边界修改。

### 8.1 参考积分收敛性

最细 `41x41` 网格：

```text
delta_6_8   = 1.174927e-3
delta_8_10  = 8.296256e-4
delta_10_12 = 3.069969e-4
```

`delta_10_12` 没有达到 `1e-8`，原因包括 B-spline support 边界可能穿过背景单元，
使普通整单元 Gauss 积分的谱收敛性下降。但 `3.07e-4` 仍比被测全矩阵偏差
`0.49~0.83` 小三个数量级，因此当前 `12x12` 参考矩阵足以支持本轮定性结论。
若后续研究低于 `1e-4` 的细微矩阵差异，应进一步分割 support 边界或使用更高阶
自适应积分。

### 8.2 相对 Frobenius 算子偏差

定义：

```text
e_K = ||K_method - K_ref||_F / ||K_ref||_F
```

| 网格 | NIRKPM | NSRKPM | NSRKPMDEV |
|---|---:|---:|---:|
| 6x6 | 0.374820 | 0.707765 | 0.707765 |
| 11x11 | 0.433877 | 0.774484 | 0.774484 |
| 21x21 | 0.468847 | 0.809077 | 0.809077 |
| 41x41 | 0.487826 | 0.826893 | 0.826893 |

拟合斜率：

```text
NIRKPM      p_K = -0.125235
NSRKPM      p_K = -0.073633
NSRKPMDEV   p_K = -0.073633
```

这里负斜率意味着全矩阵 Frobenius 偏差随 `h` 减小略微增大并趋于平台，而不是
通常意义的解误差发散。固定 `support/h` 时，局部无量纲离散模板也趋于固定；
Frobenius 范数同时计入大量高频/局部矩阵条目，因此不能单独用它判断光滑解是否
收敛。

### 8.3 内部与边界贡献

最细网格的同一全矩阵分母贡献：

| 方法 | 内部—内部贡献 | 边界相关贡献 |
|---|---:|---:|
| NIRKPM | 0.480134 | 0.086292 |
| NSRKPM | 0.806893 | 0.180763 |
| NSRKPMDEV | 0.806893 | 0.180763 |

因此本测试中的全矩阵偏差主要来自内部—内部块，不是由边界节点主导，也不支持
“DNI 高精度仅来自边界以外的对称抵消”这一特定解释。

### 8.4 稳定化幅值

`||K_stab||_F/||K_ref||_F` 随网格依次为：

```text
0.999119, 1.159163, 1.244052, 1.288246
```

最细网格上 `||K_stab||_F/||K_NI||_F=1.967242`。在当前固定支撑比和显式
Taylor 定义下，稳定化项的相对 Frobenius 幅值没有消失，而是趋向一个非零局部
模板扰动。

这不能直接判定 NSRKPM 实现错误，因为 `K_stab` 本来就不属于普通 Galerkin
参考矩阵；但它解释了为什么有限网格上 `e_K(NS)>e_K(NI)`。

### 8.5 光滑模态能量误差

最细 `41x41` 网格：

| 模态 | NIRKPM | NSRKPM/NSRKPMDEV |
|---|---:|---:|
| `sin(pi*x)sin(pi*y)` | 1.551077e-3 | 4.855163e-3 |
| `sin(2pi*x)sin(pi*y)` | 6.028345e-3 | 1.216425e-2 |
| `sin(pi*x)sin(2pi*y)` | 6.028345e-3 | 1.216425e-2 |

这些光滑模态误差随加密约二阶下降。因此应同时查看能量型误差和全矩阵
Frobenius 指标，不能只看后者。

## 9. 输出目录

### 9.1 解误差

- `benchmark/chen-2013-dni-poisson/results_three_methods_square_support_penalty/`
  - `convergence.csv`
  - `run_parameters.json`
- `benchmark/chen-2013-dni-poisson/png_three_methods_square_support_penalty/`
  - `relative_error_convergence.png`
  - `four_uniform_node_discretizations.png`

### 9.2 原始刚度矩阵

- `benchmark/chen-2013-dni-poisson/results_stiffness_operator_accuracy_square/`
  - `operator_accuracy.csv`
  - `energy_form_accuracy.csv`
  - `summary.json`
  - `matrices/grid_*/K_ref_raw.npz`
  - `matrices/grid_*/K_NIRKPM_raw.npz`
  - `matrices/grid_*/K_NSRKPM_base_raw.npz`
  - `matrices/grid_*/K_NSRKPM_stab_raw.npz`
  - `matrices/grid_*/K_NSRKPM_raw.npz`
  - `matrices/grid_*/K_NSRKPMDEV_raw.npz`
- `benchmark/chen-2013-dni-poisson/png_stiffness_operator_accuracy_square/`
  - `relative_stiffness_operator_error.png`
  - `stabilization_magnitude.png`
  - `high_order_gauss_integration_schematic.png`

## 10. 完备多项式方形核结果

五级网格整体拟合阶次：

| 解析解 | 方法 | 相对 L2 阶 | 梯度 H1 阶 |
|---|---|---:|---:|
| 二次 | NIRKPM | 1.978058 | 1.312738 |
| 二次 | NSRKPM | 1.918931 | 1.467003 |
| 二次 | NSRKPMDEV | 1.971271 | 1.468459 |
| 三次 | NIRKPM | 1.966056 | 1.279661 |
| 三次 | NSRKPM | 1.906004 | 1.443924 |
| 三次 | NSRKPMDEV | 1.950228 | 1.449219 |

## 11. 测试状态

已执行：

```bash
python3 -m unittest discover -s chen-2013-dni-poisson -p 'test_*.py' -v
python3 -m unittest benchmark/sin-cos/main/test_nsrkpmdev.py benchmark/sin-cos/main/test_nsrkpm.py
```

结果：

```text
chen-2013-dni-poisson: 6 tests passed
sin-cos RKPM tests:    11 tests passed
total:                 17 tests passed
```

当前环境没有 `pytest` 命令，因此使用 Python 标准库 `unittest` 完成验证。

关键数值一致性检查：

- `sum(nodal_area)=4`；
- RK partition/linear reproduction 误差接近机器精度；
- `K_NS-(K_NI+K_stab)` 接近机器精度；
- 标量 Poisson 下 `K_NS-K_NSDEV=0`；
- 保存的各级稀疏矩阵已重新读取并验证分解关系。

## 12. 重要注意事项

1. **高阶参考积分区域**
   当前参考矩阵在相邻四节点围成的背景单元上积分，不是在以单节点为中心的
   midpoint/Voronoi 节点域上积分。示意图已明确区分两者。

2. **NSRKPMDEV 的标量退化**
   不要将本算例中 NSRKPM 与 NSRKPMDEV 重合误判为代码没有执行 DEV；标量算子
   没有体积/偏差分解。需要真实差异时必须使用弹性算例。

3. **Frobenius 偏差的术语**
   NIRKPM 相对普通 Galerkin 参考矩阵的差可以称为积分误差；NS 方法含额外稳定项，
   更准确的名称是“相对离散算子偏差”，不能简单称为 Gauss 积分误差。

4. **不要用罚函数污染矩阵测试**
   刚度精度测试只比较 `K_Omega`。罚函数项 `alpha*C.T*C`、拉格朗日块和消元后的
   矩阵均不应进入 `K_ref_raw` 或三种 raw matrix。

5. **参考积分尚未达到 1e-8**
   当前 `12x12` 足以支持量级为 `1e-1` 的全矩阵结论，但若研究 `1e-4` 以下差异，
   必须提高参考积分质量。

6. **工作树很脏**
   当前仓库存在大量与本算例无关的已修改/未跟踪文件，包括 cantilever、punch、
   incompressible-block-3d 等目录。不要使用 `git reset --hard`、批量 checkout 或
   清理未跟踪文件。提交时只选择本任务相关文件。

7. **生成缓存**
   `__pycache__/` 是运行产生的缓存，不应作为核心交付文件。是否删除应遵循仓库
   现有忽略规则，交接阶段未执行破坏性清理。

## 13. 后续建议

按优先级建议：

1. 若目标是严格复现论文 `H1=1.06`，需继续核对论文中的 H1 定义、边界积分、
   support 参数定义、节点域构造以及拟合所用网格区间，不要通过调整稳定化系数
   强行拟合；
2. 对 Gauss 参考积分按核 support 分界线切分背景单元，或增加 `16x16/20x20`
   验证，以把参考矩阵差降到 `1e-6` 以下；
3. 完成附件规范中的可选广义特征值测试，在相同 Dirichlet 消元后比较低阶模态，
   判断稳定项是否主要影响高频模式；
4. 对不同 `support/h` 扫描全矩阵和光滑能量误差，判断当前非零局部模板扰动是否
   对支撑比敏感；
5. 若研究 NSRKPM/NSRKPMDEV 的材料分裂效果，应在平面应变弹性或近不可压缩算例中
   进行，不要继续使用标量 Poisson；
6. 为 `benchmark/chen-2013-dni-poisson/` 增加 `.gitignore` 或仓库级缓存忽略规则，减少
   `__pycache__` 和重复图片对版本状态的干扰。

## 14. 建议提交范围

如果要单独提交本主线，优先包含：

```text
docs/CHEN_2013_RKPM_HANDOVER.md
benchmark/chen-2013-dni-poisson/
src/approximation/meshfree/nsrkpmdev.py
src/approximation/meshfree/variants.py
benchmark/sin-cos/main/test_nsrkpmdev.py
benchmark/sin-cos/main/test_nsrkpm.py
benchmark/complete-polynomial/
```

提交前应人工确认是否需要纳入所有历史结果图片和矩阵 `.npz`。原始矩阵压缩后总量
约 `872 KB`，可保留以便复核；`__pycache__/` 不建议提交。
