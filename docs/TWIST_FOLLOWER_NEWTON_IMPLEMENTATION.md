# 扭矩算例：Follower 一致 Newton 与自适应步进实施指南

本文供后续 agent 实施修复使用。本文本身不是实现完成报告；所列改动和验收均待执行。

## 1. 目标与范围

对 `benchmark/twist_updated_lagrangian/main/run_twist_torque.py` 的扭矩控制流程实施以下修复：

1. 每次 Newton 残差、切线和线搜索试算均使用当前位移对应的 follower 载荷。
2. 显式加入外力对 RKPM 系数的导数，形成一致切线。
3. 按实际迭代难度调整载荷增量，失败时回滚到上一个接受状态。
4. 保留完整的迭代、线搜索和失败尝试记录。
5. 固定载荷到达 `lambda = 1`，检查完整 follower 残差后才宣布完成。

第一阶段仅实现 Newton 路径。保留现有 dead-load 调用兼容性。不要顺带改材料本构、内部稳定化公式、网格或用户选定的目标扭矩。不要把“减小残差容差要求”当作修复。

保留当前“旋转参考切向力分布”的载荷定义。它在截面伸缩或畸变时不保证当前实际扭矩严格等于 `lambda*T`。严格恒扭矩的当前构形归一化属于另一个改动，必须连同其导数另行设计。

## 2. 开始前检查

- 遵守仓库 AGENTS.md；若 `.codegraph/` 存在，先尝试 CodeGraph 定位相关符号。当前索引可能仍指向旧 `common/` 路径，未命中时读取实际 `src/` 文件。
- 查看工作树，保留用户已有修改。以执行时的文件内容为准，不以本文行号或参数快照覆盖用户设置。
- 2026-09-15 检查时，活动配置为 NSRKPM、300 N·mm、G=5704.7 MPa、K=283333 MPa、666 节点非结构网格、Newton。
- 当前存在启动错误：`BOUNDARY_ENFORCEMENT = "rkpm_dirichlet"`，而合法选项只有 `"rkpm_penalty"`；默认 scheme 在模块导入时验证，因此 CLI 覆盖也不能绕过。当前约束构造只有罚函数实现。为运行本方案应恢复受支持的 `rkpm_penalty` 并说明原因；不得仅增加一个合法字符串就宣称实现了精确 Dirichlet 约束。
- 数值试验使用唯一临时输出目录，避免覆盖用户结果。输出目录名称目前不包含材料参数，同名历史结果不能当成当前材料结果。

## 3. 关键文件与符号

| 文件 | 关注内容 |
|---|---|
| `benchmark/twist_updated_lagrangian/main/run_twist_torque.py` | `TorqueCaseConfig`、`unit_torque_force`、`top_twist_radians`、`build_torque_constraints`、`solve_torque_newton_step`、`continue_torque`、历史和 summary 导出 |
| `src/solvers/updated_lagrangian.py` | `UpdatedLagrangianNewtonSolver`、`_solve_load_factor`、`_line_search`、Newton 记录类型 |
| `src/solvers/linear.py` | 线性系统、PARDISO、SciPy 直接求解、MINRES 的能力边界 |
| `src/assemble/updated_lagrangian.py` | 内力和内部切线；可复用稀疏存储的生命周期 |
| `src/assemble/taichi_updated_lagrangian.py` | 当前实际装配后端，无需为 follower 改内部本构内核 |
| `src/solvers/constraints.py` | 罚项、自由度集合和约束处理 |
| `tests/test_twist_torque_updated_lagrangian.py` | 算例回归与新载荷模型测试 |

## 4. 现有诊断证据及其边界

在上述 NSRKPM 配置、受支持的罚边界下，内部切线方向有限差分相对误差：

- 零位移状态：约 `3.96e-11`，差分步长 `1e-5`。
- 已保存约 80 度扭转状态：约 `5.60e-11`。
- 第一增量线性求解残差约 `4.52e-12`。

现有冻结载荷算法的第一步对照：

| 初始载荷因子增量 | 扭矩增量 | Newton 修正次数 |
|---|---|---|
| 0.01 | 3 N·mm | 34 |
| 0.001 | 0.3 N·mm | 6 |
| 0.0001 | 0.03 N·mm | 2 |

这些只证明所检查状态和首步行为，不证明整个加载路径已正确。不能未经特征值或条件数检查就断言“严重病态/伪模态”是确诊原因。也不能用线性小变形扭转公式外推数千度结果并当作有限变形预测。

## 5. 方程与符号约定

`c` 是展平的 RKPM 位移系数向量，按节点交错排列 x/y/z；它不是重构后的物理节点位移。以下列向量梯度约定必须贯穿实现。

固定载荷因子 lambda 时：

```math
R(c,\lambda)=f_{int}(c)+\alpha_p C^T(Cc-\bar u)
             -f_{body}-\lambda T\widehat f(\Phi(c)).
```

本算例底部目标位移为零，罚项与 lambda 无关。若模型包含固定体力，保持 assembler 已有体力处理，不要重复减去。`f_body` 用于说明已有模型载荷的位置。

一致切线：

```math
K_{eff}=K_{int}+\alpha_p C^TC-K_{ext},
\qquad K_{ext}=\lambda T\widehat f_\phi(\nabla_c\Phi)^T.
```

Newton：

```math
K_{eff,ff}\,\delta c_f=-R_f,
\qquad c_{k+1}=c_k+\alpha\delta c.
```

外力切线的负号来自 `R = 内力 + 罚力 - 外力`。不要额外重复加入几何刚度；内部 assembler 已负责其内部一致切线。

### 5.1 单位载荷及角度导数

顶面参考坐标减去面积加权参考中心后为 `(x_a,y_a)`，分配面积为 `A_a`：

```math
J_p=\sum_a A_a(x_a^2+y_a^2),\quad w_a=A_a/J_p,
\quad \widehat f_a(\phi)=w_a
\begin{bmatrix}-y_a\cos\phi-x_a\sin\phi\\-y_a\sin\phi+x_a\cos\phi\\0\end{bmatrix}.
```

```math
\widehat f_{a,\phi}=w_a
\begin{bmatrix}y_a\sin\phi-x_a\cos\phi\\-y_a\cos\phi-x_a\sin\phi\\0\end{bmatrix}.
```

将各顶面分量放到当前载荷向量使用的自由度位置；其他分量为零。保留现有载荷离散定义，避免同时改变外力投影方式。物理节点力通过 RKPM 虚功映射到系数空间的建模一致性可另行审计，不要在本次修复中静默更换。

### 5.2 转角梯度

物理节点位移 `u = H c`，`H` 来自参考节点上的 `approx_node.supports/values`。当前实现中此重构矩阵固定。

定义当前顶面面积加权中心化坐标 `(X_a,Y_a)`：

```math
S=\sum_a A_a(x_aY_a-y_aX_a),\quad
B=\sum_a A_a(x_aX_a+y_aY_a),\quad
\phi=\operatorname{atan2}(S,B).
```

使用 `B` 表示余弦相关量，避免与约束矩阵 `C` 混淆。

```math
d\phi=\frac{B\,dS-S\,dB}{S^2+B^2},
\qquad
\nabla_{u_a}\Phi=\frac{A_a}{S^2+B^2}
\left(B\begin{bmatrix}-y_a\\x_a\\0\end{bmatrix}
-S\begin{bmatrix}x_a\\y_a\\0\end{bmatrix}\right),
\qquad \nabla_c\Phi=H^T\nabla_u\Phi.
```

参考坐标面积加权和为零，所以当前中心平移的微分在求和中抵消。实现时与 `top_twist_radians` 的面积和中心定义保持一致。

- 角度主值可以用于 sin/cos；用于历史和角度差时做 unwrap/wrap，避免跨 ±pi 时出现 2pi 假跳跃。
- `S^2+B^2` 接近零表示截面旋转识别退化。使用与参考量 `J_p^2` 相关的尺度检查，返回明确失败；不要直接除以接近零的量。
- 载荷切线是全局两个向量的外积，秩至多为 1；不等于只有顶面系数参与，因为重构梯度会传递到支持域节点。

## 6. 推荐接口设计

给 Newton 求解器增加可选外力模型，语义示例：

```python
load.evaluate(coefficients, load_factor, need_tangent=False)
# 返回：force（完整系数空间外力向量）
#       tangent（外力对系数的导数，可为 None）
#       angle 等诊断信息（可选）
```

- 实际类型和命名遵循仓库风格，定义清楚 force 是完整当前外力还是参考外力；禁止重复乘 lambda/T。
- 原有 `reference_external_force` 路径保持兼容：`force=lambda*f_ref`，外力导数为零。
- 同时传入互斥载荷接口时明确报错，不静默叠加。
- 将总残差计算集中到一个辅助函数，使 Newton 主循环、收敛检查、线搜索使用完全相同的载荷与罚项处理。
- 线搜索只需外力值，不要为每个试算组装外力切线。
- 保持模型体力、固定自由度、非零 prescribed values 和原有调用的行为。
- 新接口若暂不支持弧长，必须显式拒绝或明确维持独立旧路径；不能输出“弧长 follower 已修复”。

`K_ext` 一般非对称。使用 SciPy 一般稀疏直接求解或经过验证的一般非对称 PARDISO 模式；对 MINRES 明确拒绝。不要强制对称化。

第一版可显式组装稀疏外积并测量内存成本，不必先实现 Sherman–Morrison；后者需要额外处理分母接近零。assembler 的 tangent 可能复用内部存储，跨装配保留矩阵时必须 `.copy()`。

## 7. Newton 和线搜索

每次修正：

1. 施加当前固定自由度值，恢复节点位移和转角。
2. 计算完整 follower 外力和总残差，按自由度集合提取 `R_f`。
3. 检查残差收敛；不要在检查后另行刷新外力。
4. 装配内部切线、罚项和外力切线，求解修正。
5. 从 `alpha=1` 回溯，每个试算都重新恢复角度并计算完整 follower 残差。
6. 接受后更新系数并记录；失败则将整个尝试交回外层回滚。

沿用当前残差范数 Armijo：

```math
\|R_f(c+\alpha\delta c,\lambda)\|
\le(1-\eta\alpha)\|R_f(c,\lambda)\|.
```

对一致且足够准确的 Newton 方向，该一阶下降判据合理。不要直接删除线搜索或套用未经证明的势能判据；当前 follower 载荷及稳定化残差未必对应可用的保守总势能。

试算 `J<=0`、非有限量或转角识别退化时缩步；编程错误、维度错误不要统统吞掉伪装成构形失败。

收敛仍检查完整总残差：

```math
\|R_f\|/\max(1,\|f_{ext,f}\|)\le\varepsilon_R.
```

维持现有容差语义。额外记录实际更新范数，但不能仅因修正极小就宣布收敛。若回溯出现长期停滞，可在后续增加有证据的提前拒步策略。

## 8. 外层自适应与终点

建议初始试验值：`initial_load_increment=0.001`、`maximum_load_increment=0.01`、`minimum_load_increment=1e-7`、`max_iterations=40`。这些是当前材料/网格/扭矩的起始值，不宣称适用于软材料或任意网格。

每次从接受状态 `(c_n,lambda_n)` 出发：

```python
trial_lambda = min(1.0, lambda_n + increment)
result = follower_newton(c_n.copy(), trial_lambda)
if failed:
    # 不覆盖 c_n 和 lambda_n，不保存为接受状态
    increment *= 0.5
    # 低于最小增量时停止并保存完整失败信息
else:
    # 完整 follower 残差已收敛后才能接受
    c_n, lambda_n = result.coefficients, trial_lambda
    increment = adapt_by_difficulty(result)
```

建议第一版离散规则（按顺序判断）：

| 实际修正次数 N、修正期间最小 alpha | 下一步倍率 |
|---|---|
| N <= 5 且 alpha_min >= 0.5 | 1.3 |
| N <= 10 且 alpha_min >= 0.125 | 1.0 |
| 其他 | 0.5 |

倍率更新后限制在最小/最大增量之间，失败重试则不能夹回最小值导致死循环。排除最终收敛记录的 `alpha=0`；N=0 时明确定义 `alpha_min=1`。目标剩余量小于最小增量时允许一次截断终点尝试，失败后的终止规则要明确。

接受状态自洽后，在本算例线性幅值载荷下应满足：

```math
R(c_n,\lambda_n+\Delta\lambda)
\approx -\Delta\lambda T\widehat f(\Phi(c_n)).
```

近似号只来自上一步残差容差。验证减半载荷增量确实相应减少初始残差。

最后一步在固定 `lambda=1` 下求解，不允许过冲后直接宣布完成。不用放宽 completion tolerance 替代力平衡。负扭矩通过 T 的符号处理，lambda 仍从 0 到 1。

## 9. 日志、结果与失败处理

每条修正记录至少包含：load_step、attempt、iteration、lambda、residual_norm、relative_residual、step_length、原始修正范数、实际修正范数、J_min、当前 follower 角度、是否收敛。

- 失败尝试也保存；区分尝试日志与接受状态历史，不把失败构形写入接受帧序列。
- 当前 `torque_iteration_record` 丢掉 `step_length`，必须补齐数据类和 CSV。
- 当前 rejected 日志先减半再打印“被拒绝目标”，应先保存真正失败的目标，再打印新的重试目标。
- 显示失败原因和可用异常链；最终无收敛点也能安全写失败记录。
- summary 记录材料、完整步长策略、载荷模型、是否使用外力一致切线、最终完整 follower 残差、名义扭矩和当前实际扭矩。
- 配置打印不得声称实现了不存在的边界类型。

## 10. 必须完成的验证

### A. 导数与载荷定义

1. 单位力及角度导数与中心差分一致。
2. 转角对系数的梯度验证，覆盖非零旋转、平移和跨角度分支附近；角度差用 wrap。
3. 完整外力导数以及完整总残差切线方向差分验证，覆盖零状态和代表性非零状态。跨装配保存 tangent 时复制。
4. 扫描多个差分步长（例如 `1e-4,1e-5,1e-6`，结合位移尺度调整），观察误差趋势，不能只挑一个碰巧通过的值。
5. dead 模式外力导数为零；T 的正负均正确。

### B. 控制流程

1. 整个线搜索使用试算状态的新载荷。
2. 每个接受状态用自身位移独立重算完整 follower 残差，满足容差。
3. 拒步保持接受状态不变，有限次失败后正确停止。
4. 难步不增长，终点精确固定于 lambda=1，最终收敛记录不污染 alpha_min。
5. 固定外力旧接口仍可工作，不破坏其他算例。
6. MINRES 对非对称 follower 切线明确拒绝。

### C. 实际算例

1. 先做小网格小载荷，再用当前 666 节点网格测试首步和多个连续步。
2. 记录修正次数、回溯次数、运行时间和实际残差，与旧冻结载荷诊断比较。新旧算法求解问题不同，不能仅凭角度改变判错。
3. 对相同物理载荷做初始/最大步减半试验，比较相同载荷点的扭矩—转角响应和完整残差；不要比较不同 lambda 的行号。
4. 当前 300 N·mm 路径如在合理预算内可完成，运行到目标。若失败，报告最后自洽状态、失败载荷、残差、alpha、J_min 与明确原因；不宣称物理极限已被证明。
5. 软材料 G=80.194、K=400889.806 的高载荷问题另列压力测试，不作为此改动必须成功的无条件承诺。

按项目现有测试框架运行相关测试；环境无 pytest 时可用 `venv/bin/python -m unittest`。避免把导入失败误报为 Newton 数值失败。

## 11. 交付与后续边界

提交可审查的代码差异、相关测试、诊断输出路径和简短说明。明确哪些是真正运行结果，哪些只是候选参数。不要覆盖或删除用户旧结果。

固定载荷 Newton 在真实极限点仍可能失败。一致 follower 修复后，如有路径和切线证据支持，再将相同载荷模型接入弧长法，使用 `q = -T*f_hat(Phi(c))` 和同一 `K_eff`，并保持跨步路径方向；不要每步重置方向后宣称能越过极限点。

不得把当前注释中的“约 210 N·mm 极限”作为物理定论。前次最后微小弧长步失败与载荷刷新、终点逻辑有关，不能据此证明材料或结构失稳。
