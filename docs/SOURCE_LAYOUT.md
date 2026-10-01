# 计算力学公共源码架构

## 分层原则

可复用程序全部位于 `src`。目录之间保持以下依赖方向：

```text
preprocessing ──> core <── approximation
                         <── materials
preprocessing + approximation + materials
                         └──> formulations ──> assemble ──> solvers
                                              └──> data_io / postprocessing
analysis ──> core + approximation + assemble + solvers
```

`preprocessing` 回答“计算域是什么”，`approximation` 回答“如何近似未知场”。
因此网格读取、点云、命名边界集合和空间搜索不依赖 RKPM；RKPM 位于
`approximation/meshfree`，未来有限元、MLS 和 IGA 可以作为同级目录加入。

## 当前目录

```text
src/
├── analysis/                     # 模型到解的统一高层分析入口
│   └── linear.py                 # LinearAnalysis 与分析结果
├── core/                         # 计算模型和公共张量约定
├── preprocessing/
│   ├── readers/                  # 文本网格及可选 meshio 适配器
│   │   └── gmsh.py               # 无第三方依赖的 ASCII Gmsh 2.2/4.x reader
│   ├── mesh.py                   # MeshData / CellBlock
│   ├── point_cloud.py            # PointCloud
│   ├── neighborhoods.py          # 与近似方法无关的空间搜索
│   ├── nodal_integration.py      # 从 tri/quad/tet/hex 生成节点控制体及几何矩
│   └── model_builder.py          # 生成 ComputationalModel
├── approximation/
│   ├── base.py                   # Approximation 协议
│   ├── result.py                 # CSR 式 ShapeFunctionData 支撑池与逐点只读视图
│   ├── kernels.py                # PD/RKPM 共用径向 B-spline 核及导数
│   ├── peridynamics.py           # typed PD 键、梯度及六种方法入口
│   ├── PD/                       # typed PD 公共导入包
│   └── meshfree/
│       ├── kernels.py             # B-spline 核及导数
│       ├── polynomial_basis.py    # 完备多项式基及导数
│       ├── nodal_cells.py         # 裁剪 Voronoi 积分胞与几何矩
│       ├── geometry.py            # RKPM 近似数据与再生诊断
│       ├── rkpm2d.py              # typed 二维 RKPM
│       └── rkpm3d.py              # typed 三维 RKPM
├── materials/                    # Neo-Hookean、小变形及有限应变 J2 弹塑性
│   ├── j2_saturation.py          # 小变形 J2 + 饱和硬化、一致切线
│   ├── finite_strain_contracts.py # 有限应变状态、响应和异常合同
│   ├── finite_strain_j2.py       # 乘法分解 Hencky J2 与 dP/dF
│   ├── finite_strain_j2_numba.py # Numba CPU 材料点实现
│   └── finite_strain_j2_taichi.py # Taichi CPU/CUDA 材料点实现
├── formulations/
│   ├── hyperelastic/             # Total-Lagrangian 运动学
│   ├── finite_strain/             # 弹塑性总变形梯度重构
│   └── updated_lagrangian/       # Updated-Lagrangian 运动学
├── assemble/
│   ├── elasticity.py             # 二维/三维线弹性 K、f 和稳定化
│   ├── peridynamics.py           # PD/CPDGL/NSCPD/BAPD 稀疏装配
│   ├── hyperelastic.py           # TL 超弹性内力和一致切线
│   ├── updated_lagrangian.py     # UL 超弹性残量、切线及后端分派
│   ├── updated_lagrangian_backend.py # 后端选择与线程配置
│   ├── small_strain_plasticity.py # 小变形 J2 状态感知残量/一致切线装配
│   ├── finite_strain_plasticity.py # Gauss/NIRKPM 有限应变 J2 参考装配
│   ├── finite_strain_stabilized_plasticity.py # NSRKPM/NSRKPMDEV 塑性 Taylor 装配
│   ├── finite_strain_numba.py    # Numba 材料点与参考弱式收缩
│   ├── finite_strain_taichi.py   # Taichi 材料点装配入口
│   ├── finite_strain_spatial.py  # 与参考装配等价的空间弱式适配
│   ├── fbar.py                   # UL 重叠 dilatational-domain F-bar
│   ├── numba_punch.py            # Punch 材料 Numba 装配后端
│   ├── taichi_updated_lagrangian.py # 三维 UL 统一 Taichi 后端
│   └── poisson/                  # 泊松刚度、Taylor/Gauss 积分和源项
├── solvers/                      # 独立线性、TL/UL、大小变形塑性 Newton 求解器
│   ├── linear.py                 # LinearSystemSolver 与三类线性约束
│   ├── finite_strain_plasticity.py # 状态安全切步、线搜索与提交
│   └── small_strain_plasticity.py # 荷载步 + state_n/commit 的小变形弹塑性 Newton
├── integration/                  # 积分层
│   ├── base.py                   # IntegrationScheme 抽象：模型可容纳的积分数据契约
│   ├── nodal.py                  # 节点积分数据与归一化胞矩
│   ├── background_cells.py       # 背景胞 Gauss 数据、参考规则和 cell→point offsets
│   ├── quadrature.py             # QuadratureData：逐积分点视图与显式层级 offsets
│   └── stabilization/            # 稳定化策略扩展点
├── data_io/                      # 机器可读结果输出；避免与标准库 io 冲突
│   ├── finite_strain_checkpoint.py # 有限应变提交状态 NPZ/JSON 续算
│   └── vtk.py                    # 统一 VTK 写出
├── verification/                 # 制造解及数值误差验证扩展点
└── postprocessing/               # 场恢复、误差及收敛分析扩展层
    ├── fields.py                 # 公共场恢复、位移模和压力
    └── metrics.py                # 公共场误差、L2/RMS/H1/收敛率统计
```

`approximation/PD` 与 `approximation/meshfree` 是并列的 typed 近似方法族。
二者只共享 `ComputationalModel`、空间搜索和公共核函数，不共享可变求解器状态。
2026-09-13 已删除 `QSsolver2D` 及其旧预处理、求解、验证、文本输出和导入转发层。

## Typed Assembly 边界

正式 RKPM assembler 不再读取 benchmark 或历史 solver 上的平行数组。构造时的
离散数据入口统一为：

```python
assembler = LinearElasticRKPMAssembler(
    model, approximation_data, material_matrix)
result = assembler.assemble()
```

- `ComputationalModel` 提供节点、积分数据、命名集合、边界条件和载荷；
- `RkpmApproximationData` 提供支撑、形函数及其导数；
- 材料和稳定化参数属于 assembler 配置，不属于离散数据；
- 位移迭代量和载荷因子等运行状态由 solver 在每次装配时传入。

`ShapeFunctionData` 以 `offsets + flat_supports` 作为支撑拓扑的唯一存储，
`flat_values`、`flat_gradients`、`flat_hessians` 和三阶导数共享同一套 offsets。
`supports`、`values`、`gradients`、`hessians` 等逐点属性只是这些连续数组的只读、
零拷贝切片，用于兼容尚未迁移到平坦接口的 Python 组装代码。Numba 直接消费
这些平坦数组；Taichi 仅在创建后端时复制一次到设备字段，不再构造填充矩阵。

背景胞 Gauss 数据使用 `cell_point_offsets` 保存 cell→integration-point 的层级
关系，`QuadratureData` 会保留该索引。当前没有为尚不存在的 FEM/IGA/DOF 流程
预设通用索引框架；新增层级时继续使用有明确语义的 offsets 数组。

TL/UL assembler 遵守相同边界，直接接收 typed model 与近似数据。
assembler 不允许访问 `rkpm_*`、`integration_*` 等历史对象属性。底层矩阵 kernel 仍保留数组参数，
但它们是 assembler 内部算法接口，不是 `ComputationalModel → Approximation →
Assembly → Solver` 主流程的数据入口。

## 公共导入

顶层 `src/hyperelastic.py` 和 `src/updated_lagrangian.py` 兼容聚合模块已删除。
`formulations` 不再转发装配器或装配结果类型，旧 `acceleration.numba` 转发包也已删除。
装配器从 `assemble` 导入，Numba 内核从 `assemble.numba_punch` 导入。
算例应从实际功能包导入，避免模块名与功能目录重叠：

```python
from materials import NeoHookean, UpdatedLagrangianNeoHookean
from assemble import TotalLagrangianRKPMAssembler, UpdatedLagrangianRKPMAssembler
from solvers import LoadSteppedNewtonSolver, UpdatedLagrangianNewtonSolver
```

正式装配使用分类接口中的 typed assembler：

```python
from assemble.elasticity import LinearElasticRKPMAssembler
from assemble.hyperelastic import TotalLagrangianRKPMAssembler
from assemble.poisson import PoissonRKPMAssembler
from assemble.updated_lagrangian import UpdatedLagrangianRKPMAssembler
```

`assemble_rkpm_elasticity`、`assemble_vector_load` 等数组函数保留给 assembler
内部实现、历史兼容层和算子级验证，不应由新的求解流程直接编排。
`assemble_direct_vector_load` 是明确的例外：它用于直接系数载荷，不经过
非插值 RKPM 场重构；需要一致弱式载荷时仍使用 `assemble_vector_load`。

物理装配结果先经过约束处理，转换为统一的 `AlgebraicSystem(A, b)`；底层
`LinearSystemSolver` 只消费该代数系统，不读取 approximation、约束或历史
solver 状态：

```python
assembly = assembler.assemble()
constraints = build_rkpm_dirichlet_constraints(model, approximation_data)
prepared = prepare_linear_system(assembly, constraints=constraints)
algebraic = LinearSystemSolver().solve(prepared.system)
solution = recover_linear_solution(prepared, algebraic)
```

Newton 增量方程使用同一个 `AlgebraicSystem` 和返回类型
`AlgebraicSolveResult`；需要对称 Jacobi 平衡时配置
`LinearSystemSolver(equilibrate=True)`，残差仍在原始系统上计算。

`FixedDofConstraints` 用于确切的系数自由度消元；`LinearConstraints` 用于
`C @ coefficients = values`，包括 RKPM 非插值形函数重构后的 Dirichlet 条件；
`PenaltyConstraints` 提供同一约束的罚函数执行方式。
因此当前线性主流程为 `ComputationalModel → RKPM2D/PD → typed Assembly →
LinearSystemSolver`。

## 统一线性分析入口

新算例不再自行保存并串联每一层的临时状态，而是通过 `LinearAnalysis` 执行完整
流程。分析入口只负责流程编排；材料参数和公式选择仍由 assembly callable 封装，
因此分析层不需要识别某一个具体 assembler：

```python
from analysis import LinearAnalysis, LinearAnalysisOptions
from approximation.meshfree import RKPM2D, RKPMOptions
from assemble.elasticity import LinearElasticRKPMAssembler

rkpm = RKPM2D(RKPMOptions(horizon=horizon, order=1))

def assemble(model, approximation_data):
    return LinearElasticRKPMAssembler(
        model,
        approximation_data,
        material_matrix,
        stabilization_material=material_matrix,
        stabilization_scale=1.0,
    ).assemble()

result = LinearAnalysis(
    model,
    rkpm,
    assemble,
    options=LinearAnalysisOptions(boundary_enforcement="lagrange"),
).run()

coefficients = result.solution.coefficients
nodal_coefficients = result.coefficient_field
```

`LinearAnalysisResult` 同时保留 `model`、`approximation`、`system` 和 `solution`，
便于后处理和数值诊断，不要求 assembler 或 solver 持有可变的宿主对象。边界执行
方式可选：

- `lagrange`（默认）：按 RKPM 重构场精确施加 Dirichlet 条件；
- `penalty`：使用相同的重构约束，并要求给出正的 `penalty_parameter`；
- `direct`：直接约束系数自由度，只适用于插值型近似或明确的系数/ghost 约束；
- `none`：不从 model 创建边界约束，仍可传入额外 `FixedDofConstraints`。

RKPM 的 `lagrange` 和 `penalty` 模式分别使用积分点近似和节点边界近似。
`run()` 在积分点装配，并按需在 `model.nodes` 上重新求值构造边界约束；
两者坐标和顺序相同时复用已有数据。预装配流程通过
`solve(approximation, system, boundary_approximation=nodal_data)` 提供边界数据。
结果的 `coefficient_field` 是 RKPM 系数，`field` 仅保留为兼容别名，不是重构位移。

非线性求解器统一接收 `constraints=NonlinearConstraintHandler(...)`；直接位移数组
表示不随载荷改变的实际值，回调表示给定载荷参数下的实际值。线性加载幅值通过
`load_scaled_displacement(amplitude)` 显式转换。TL 的乘子约束单独使用
`linear_constraints` 参数。迁移示例见 [接口迁移说明](SOURCE_API_MIGRATION.md)。

UL 后端选择和线程配置位于 `assemble/updated_lagrangian_backend.py`，
统一连续支撑池由 `ShapeFunctionData` 持有，Numba/Taichi 按需导入。通用 VTK 写出仍在
`data_io/vtk.py`，算例目录发现、
默认范围和批量导出 CLI 位于 `benchmark/tools/export_vtk.py`。

基础模块应使用功能路径，避免跨层循环依赖：

```python
from core.tensor import stress_to_voigt
from preprocessing.readers import read_mesh
from approximation import ShapeFunctionData
```

## 从原 `common` 目录的迁移

| 原位置 | 新位置 |
|---|---|
| `common/nsni_pd_libs.py` | `approximation/peridynamics.py` + `assemble/peridynamics.py` |
| `common/hyperelastic/neo_hookean.py` | `materials/neo_hookean.py` |
| `common/hyperelastic/kinematics.py` | `formulations/hyperelastic/kinematics.py` |
| `common/hyperelastic/assembly.py` | `assemble/hyperelastic.py` |
| `common/hyperelastic/newton.py` | `solvers/total_lagrangian.py` |
| `common/updated_lagrangian/material.py` | `materials/updated_lagrangian.py` |
| `common/updated_lagrangian/kinematics.py` | `formulations/updated_lagrangian/kinematics.py` |
| `common/updated_lagrangian/assembly.py` | `assemble/updated_lagrangian.py` |
| `common/updated_lagrangian/newton.py` | `solvers/updated_lagrangian.py` |
| `common/updated_lagrangian/numba_punch.py` | `assemble/updated_lagrangian/numba_punch.py` |
| `common/write_rkpm_vtk.py` | `data_io/vtk.py` |

测试通过 `pyproject.toml` 将 `src` 加入模块搜索路径。独立运行尚未改为命令行
入口的历史算例，会在脚本开始处临时加入仓库的 `src` 目录；安装开发版本后可
逐步移除这些兼容代码。
