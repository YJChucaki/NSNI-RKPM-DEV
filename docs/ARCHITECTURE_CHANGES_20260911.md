# 2026-09-11 程序架构变更

本文记录 2026-09-08 之后合入工作区的公共架构变化。公式背景仍以
[`PROGRAM_ARCHITECTURE.md`](PROGRAM_ARCHITECTURE.md) 和
[`UPDATED_LAGRANGIAN_ARCHITECTURE.md`](UPDATED_LAGRANGIAN_ARCHITECTURE.md)
为准；本文用于代码审查、迁移和回归测试选型。

## 1. 公共入口收敛到功能包

已删除仓库根层的 `src/hyperelastic.py` 和 `src/updated_lagrangian.py` 聚合模块。
新代码必须从实际负责功能的包导入：

```python
from materials import UpdatedLagrangianNeoHookean
from assemble import UpdatedLagrangianRKPMAssembler
from solvers import UpdatedLagrangianNewtonSolver
```

TL 同样从 `materials`、`assemble` 和 `solvers` 导入。这样材料、装配和算法层之间的
依赖方向可由目录直接表达，也避免聚合模块与功能包同名造成循环导入或接口漂移。

## 2. UL F-bar 成为独立的非局部体积通道

`src/assemble/fbar.py` 新增以下公共对象：

- `FBarDomain`：一个目标积分胞及其参考体积加权的源胞集合；
- `FBarDomainSet`：每个积分点一个、允许相互重叠的 dilatational domain；
- `build_structured_fbar_domains()`：按结构化网格面邻接构造 one-ring 或多 ring 域；
- `FBarProjectionState`：保存原始/投影 `J`、压力和重构 `Fbar` 的诊断状态。

F-bar 域与 RKPM 支持域是两套不同拓扑。前者只负责

```text
J_C --P_IC--> Jbar_I
```

后者继续定义形函数、梯度和 Hessian。`UpdatedLagrangianRKPMAssembler` 通过
`fbar_domains` 接收固定参考域，并完整组装投影体积能的一阶、二阶位移导数；原有
DEV Taylor 通道保持独立。F-bar 要求材料提供可加性体积响应
`volumetric_response(J) -> VolumetricResponse`，因此当前只支持
`UpdatedLagrangianNeoHookean`，不适用于体积/等容拆分仅作诊断的 Punch 材料。

当前 F-bar 非局部稀疏耦合只走 Python 参考装配后端，不能与 `numba`、
`taichi_cpu` 或 `taichi_cuda` 强制组合。Cook membrane 以
`NSRKPMDEV_FBAR` 暴露该方法；旧 PPS 仍仅属于二维小变形线弹性，二者不可混用。

## 3. Taichi 后端由 Punch 专用改为统一 UL 后端

`src/assemble/taichi_punch.py` 已替换为
`src/assemble/taichi_updated_lagrangian.py`。统一后端支持：

- Punch Neo-Hookean；
- 等容/体积可加的 `UpdatedLagrangianNeoHookean`；
- `none`、`full` 和 `isochoric` 三种 Taylor 通道；
- CPU/CUDA 架构选择、压缩块散射映射和离线编译缓存。

因此三维 punch 与 twist 使用同一个 Taichi 实现。Numba 仍是 Punch 材料的独立
编译路径；Python 参考装配仍是功能完整性和方向导数验证基线。

## 4. 网格预处理扩展到三维拓扑

`nodal_integration_from_mesh()` 现在同时接受：

- 二维 `triangle` / `quad`；
- 三维 `tetra` / `hexahedron`。

三维节点控制体由 vertex--edge--face--cell 的重心细分构造，并返回关于节点的
归一化一阶、二阶矩。`mesh_characteristic_spacing()` 也改为基于显式单元边模板，
可用于二维和三维网格。twist 的均匀/非均匀四面体网格因此可直接经
`MeshData -> NodalIntegrationData -> ComputationalModel` 进入公共流程。

## 5. 载荷与 VTK 输出接口

`assemble_direct_vector_load()` 为直接系数边界提供对偶的节点力入口：选定节点直接
接收 `weight * value`，不再经过非插值 RKPM 形函数重构。需要一致弱式载荷时仍使用
`assemble_vector_load()`。

`write_point_data_vtu_3d()` 新增可选 `cells` 参数。传入 `CellBlock` 时写出真实的
triangle/quad/tetra/hexahedron/wedge/pyramid 拓扑；省略时保留每点一个
`VTK_VERTEX` 的兼容行为。punch 和 twist 现在可输出包含体单元连接关系的 `.vtu`，
位移、压力和 Cauchy 应力仍是统一点字段。

## 6. 算例层变化

- UL Cook membrane 使用固定载荷增量，增加 `NSRKPMDEV_FBAR`、F-bar 状态字段和
  四方法收敛绘图；失败时通过增加 `LOAD_STEPS` 从头重算，不再隐式自适应缩步。
- UL punch 直接使用公共 typed model、直接节点压力载荷、统一 Taichi 后端和
  Pardiso 线性求解器；新增 `msh33` 单次装配/求解后端基准。
- UL twist 使用公共三维节点积分和真实网格拓扑 VTK；网格生成器支持非均匀轴向
  分布，求解、极限搜索和后处理共享同一离散入口。

## 7. 回归边界

本轮架构变更至少由以下测试覆盖：

```text
tests/test_fbar.py
tests/test_preprocessing.py
tests/test_assemble.py
tests/test_updated_lagrangian.py
tests/test_updated_lagrangian_3d.py
tests/test_cook_membrane_updated_lagrangian.py
tests/test_punch_full_ul.py
tests/test_twist_updated_lagrangian.py
```

修改 F-bar 投影、Taichi 材料分派、三维控制体或 VTU 拓扑时，应重新运行上述测试，
并保留残量方向导数、切线对称性、体积守恒和 VTK connectivity 校验。
