# RKPM 超弹性程序架构

## 设计边界

超弹性实现采用 Total Lagrangian 形式。参考构形中的 RKPM 支持域、形函数、
一阶/二阶导数、积分体积及积分胞矩只预计算一次；材料状态、内部残量和切线在
每次 Newton 迭代中重新计算。

现有线性 `NSRKPMDEV` 不直接改造成非线性类。新的超弹性层分成四部分：

1. `voigt.py`：唯一的工程应变/应力 Voigt 约定；
2. `kinematics.py`：`F`、`F_,a`、Green--Lagrange 应变及 `B^E`；
3. `neo_hookean.py`：与离散方法无关的 Neo-Hookean PK2 材料；
4. `src/assemble/hyperelastic.py` 与 `src/solvers/total_lagrangian.py`：
   RKPM 局部/全局装配和非线性增量求解。

## 材料接口

主入口采用 `material.evaluate(F)`，而不是只输入 `E`。这样可以直接检查
`J = det(F) > 0`，避免从 `C = F.T @ F` 恢复 `sqrt(det(C))` 时掩盖翻转构形。

`MaterialResponse` 返回：

- 等容/体积应变能；
- 等容/体积 PK2 应力；
- 等容/体积一致材料切线 `dS/dE`；
- 当前 `J`。

严格稳定化切线需要的 `H = d(D_iso)/d(e)` 是按需计算项，不放进每次普通
材料调用，以免给未稳定的 NIRKPM 和调试阶段增加不必要成本。

## 求解器接口

```text
ReferenceRKPMGeometry
    nodes, supports, shape, gradient, hessian
    volume, first_moment, second_moment

TotalLagrangianAssembler
    assemble(displacement_coefficients, load_factor, need_tangent)
        -> residual, tangent, state_at_integration_nodes

NewtonSolver
    solve(initial_coefficients, load_steps)
        -> converged coefficients, iteration history
```

组装器不保存跨迭代材料历史，因为当前 Neo-Hookean 是路径无关材料。载荷步、
line search、位移约束和收敛准则属于 `NewtonSolver`，不进入材料类。

## 与 TeX 推导的必要差异

TeX 的简化稳定项假设积分胞关于粒子点的一阶矩为零。当前代码的非均匀
Voronoi 胞以及物理边界裁剪胞不满足该假设，且现有小变形实现已经使用
`integration_first_moment`。

因此后续组装器必须二选一：

- 保留粒子为 Taylor 展开点，并实现完整的一阶矩和二阶矩项；这是默认方案，
  能与现有小变形 NSRKPMDEV 保持一致；
- 把展开点移到积分胞形心，并在形心重新求 RKPM 形函数及导数。

不能直接忽略现有的一阶矩，否则边界胞和非均匀网格的小变形极限会改变。

另外，有限变形稳定切线一般不能在组装结束后强制执行 `(K + K.T)/2`。
只有残量--切线方向导数测试证明离散切线本身对称时，才可以利用对称存储。
