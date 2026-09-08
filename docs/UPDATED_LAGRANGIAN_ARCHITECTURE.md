# 更新拉格朗日超弹性程序架构

本包与 `src/formulations/hyperelastic` 的 Total-Lagrangian 实现完全分离。两者不互相
导入，类名、求解器状态和 Cook 结果目录也相互独立。

## 离散弱式

在每个积分胞形心 `X_K` 计算参考形函数梯度 `G_I` 与 Hessian `G_I,a`，迭代中
更新：

1. `F`、`F_,a`、`J`；
2. 空间梯度 `g_I = F^{-T} G_I` 及其材料梯度；
3. PK2 应力/材料切线及 push-forward 后的 Cauchy 应力；
4. 标准空间残量 `omega J A:sigma`；
5. 仅等容通道的 Taylor 修正
   `omega J M^{ab} A^{dev}_{,a}:sigma_iso,b`。

积分点放在积分胞形心，`M^{ab}` 是关于该形心的归一化二阶矩，所以推导中的
一阶矩为零条件在离散几何上成立。

## 一致线性化

`UpdatedLagrangianRKPMAssembler` 显式实现：

- 当前体积 `J` 的变化；
- 空间试函数梯度与其材料梯度的变化；
- 总 Cauchy 应力的材料与几何变化；
- 等容 Cauchy 应力梯度的变化；
- `d C_iso / d E` 对应的材料三阶导数。

三阶导数仅在启用稳定化时，通过材料切线的受控中心差分计算；全局残量和切线
仍按解析方向线性化组装。`tests/test_updated_lagrangian.py` 直接用残量中心差分验证
整个切线。

## Newton 求解流程

`UpdatedLagrangianNewtonSolver` 的载荷步主循环按数学顺序显式构造：

1. `R_total = R + R_penalty`；
2. `R_free = R_total[free_dofs]` 并检查相对残差；
3. `K = K_T + K_penalty`；
4. `K_free_free Delta_u_free = -R_free`；
5. Armijo 线搜索得到步长；
6. 更新自由位移并恢复给定位移。

`ULNewtonOptions` 不在 `src/solvers` 中设置默认值。每个算例的 `main` 必须显式
定义 `load_steps`、`maximum_iterations`、`residual_tolerance`、
`line_search_reduction`、`minimum_step_length` 和 `armijo_coefficient`，再将其
传入 solver；这样求解策略属于算例配置，solver 只负责执行统一算法。

增量方程通过统一的 `AlgebraicSystem` 和
`LinearSystemSolver(equilibrate=True)` 求解。UL Newton 采用残差收敛判据；相对
位移增量仅记录到迭代历史中用于诊断，不参与退出判定。
