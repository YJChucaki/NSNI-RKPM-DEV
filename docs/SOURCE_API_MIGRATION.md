# 源码接口迁移：约束、线性分析与输出

本次保留原有数学公式、塑性状态提交规则和求解算法，收敛重复接口。

## 非线性约束

SmallStrainNewtonSolver、UpdatedLagrangianNewtonSolver、
UpdatedLagrangianArcLengthSolver 和 LoadSteppedNewtonSolver 不再接收
`fixed_dofs`、`fixed_values`、`prescribed_values`、`penalty_constraints` 散装参数。
这些参数在构造约束对象时设置。求解器不再提供转发的约束属性，使用
`solver.constraints.fixed_dofs`、`solver.constraints.free_dofs` 等访问。

```python
from solvers import NonlinearConstraintHandler, load_scaled_displacement

constraints = NonlinearConstraintHandler(
    assembler.num_dofs,
    fixed_dofs=fixed.dofs,
    prescribed_values=load_scaled_displacement(fixed.values),
    penalty_constraints=penalty,
)
solver = SmallStrainNewtonSolver(
    assembler,
    reference_external_force=force,
    constraints=constraints,
    options=options,
)
```

直接位移的三种表达：

- `prescribed_values=values`：各加载步均保持该实际值。
- `prescribed_values=load_scaled_displacement(amplitude)`：从零线性加载。
- `prescribed_values=lambda factor: ...`：回调返回该参数下的实际值，不再次缩放。

旧小变形/TL 的 `fixed_values` 是线性加载幅值，迁移时必须使用上述转换函数；
旧 UL 的 `prescribed_values` 保持原样传入 handler。
求解器的载荷因子仍按原有日程变化；本次不改变罚约束类型的语义：
`PenaltyConstraints` 的目标为载荷系数乘幅值；`ULPenaltyConstraints` 的数组同样
表示幅值，回调则返回实际目标。

TL 的原 `constraints=LinearConstraints(...)` 改为
`linear_constraints=LinearConstraints(...)`，用于乘子方程；直接/罚约束统一放入
`constraints=NonlinearConstraintHandler(...)`。乘子和罚约束仍不能同时启用。

弧长求解器仍只支持与载荷无关的直接位移约束，没有扩展数值能力。

## 线性分析

`LinearAnalysis.run()` 在积分点上计算装配近似，在节点上计算边界近似。
没有重构边界条件时不做额外求值；积分点与节点完全对应时复用结果。

预装配入口：

```python
result = analysis.solve(
    integration_approximation,
    system,
    boundary_approximation=nodal_approximation,
)
coefficients = result.coefficient_field
```

`result.approximation` 保持为装配数据，`result.boundary_approximation` 保存边界数据。
未显式提供边界数据时，`solve()` 仍允许复用节点上的装配数据，并检查坐标和顺序。
`result.field` 暂时兼容，但它只是系数数组；物理位移需通过形函数重构。

## 后端与 VTK

- UL 后端配置移至 `assemble.updated_lagrangian_backend`；连续支撑池由
  `ShapeFunctionData` 统一持有，数值装配公式留在原模块。
- Python 后端及公共包导入不加载 Numba/Taichi。`auto` 仅在支持 Numba 的几何/材料组合下探测它。
- `data_io.vtk` 只保留接收显式数据的通用写出和校验函数。
- 原 VTK 算例 CLI、目录扫描、默认范围及 Voronoi 几何准备迁移到：

```bash
venv/bin/python benchmark/tools/export_vtk.py --case sin-cos --root /path/to/results
```

导出文件格式和默认算例路径保持不变。有限应变稳定化切线优化不在本次范围内。

## 验证记录

使用项目 `venv/bin/python` 和 unittest（该环境没有 pytest）：

- 132 项相关回归通过：分析、约束、TL/UL、三维后端一致性、Gauss 装配、
  小变形塑性、有限应变求解和 checkpoint。
- 材料目录 46 项测试通过。
- 最后补跑的分析/接口/随动力回归 35 项、TL 回归 4 项通过。
  各组存在重叠，不作为独立测试总数相加。
- Python 语法检查、旧构造参数调用扫描和 `git diff --check` 通过。

全量 `unittest discover -s tests` 运行 335 项，存在 1 个失败和 6 个错误：
Cook 膜积分点不匹配；Punch 旧诊断属性缺失；两个不同算例的 `run_punch`
同名导入冲突；Twist 测试对罚约束的旧假设以及重构位移精度断言。
在临时目录恢复本次修改前的 UL 装配器和求解器（这两个文件原先无未提交改动），
对相同失败进行对照，复现相同的 1 个失败和 6 个错误。未将这些已有问题纳入本次改造。
