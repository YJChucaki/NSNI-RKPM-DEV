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
│   ├── boundaries.py             # 边界点分类与历史二维自由度编排
│   ├── legacy_2d_geometry.py     # 历史二维网格、体积、邻域表和键状态
│   └── model_builder.py          # 生成 ComputationalModel
├── approximation/
│   ├── base.py                   # Approximation 协议
│   ├── result.py                 # ShapeFunctionData
│   ├── kernels.py                # PD/RKPM 共用径向 B-spline 核及导数
│   ├── legacy_2d.py              # 历史二维状态与旧 API 转发层
│   ├── PD/                       # 历史二维 peridynamic 方法
│   │   └── legacy.py             # PD / CPDGL / NSCPD / BAPD 等实现
│   └── meshfree/
│       ├── kernels.py             # B-spline 核及导数
│       ├── polynomial_basis.py    # 完备多项式基及导数
│       ├── rkpm_shapes.py         # RKPM correction、形函数及导数求值器
│       ├── nodal_cells.py         # 裁剪 Voronoi 积分胞与几何矩
│       ├── geometry.py            # RKPM 参考几何数据对象
│       ├── stabilization.py       # none/full/deviatoric 等稳定化策略
│       ├── variants.py            # NIRKPM/NSRKPM/PPS/剪切稳定化变体
│       ├── nsrkpmdev.py           # 二维 RKPM 流程编排与兼容私有接口
│       └── legacy.py              # 旧 meshfree 导入路径兼容层
├── materials/                    # Neo-Hookean 等本构
├── formulations/
│   ├── hyperelastic/             # Total-Lagrangian 运动学
│   └── updated_lagrangian/       # Updated-Lagrangian 运动学
├── assemble/
│   ├── elasticity/               # 二维/三维线弹性 K、f 和稳定化
│   ├── hyperelastic/             # TL 超弹性内力和一致切线
│   ├── updated_lagrangian.py     # UL 超弹性残量、切线及后端分派
│   ├── fbar.py                   # UL 重叠 dilatational-domain F-bar
│   ├── numba_punch.py            # Punch 材料 Numba 装配后端
│   ├── taichi_updated_lagrangian.py # 三维 UL 统一 Taichi 后端
│   └── poisson/                  # 泊松刚度、Taylor/Gauss 积分和源项
├── solvers/                      # 独立线性、TL/UL Newton 求解器
│   ├── linear.py                 # LinearSystemSolver 与三类线性约束
│   └── legacy_2d.py              # 历史二维 Jacobian、约束和求解循环
├── integration/                  # 积分及稳定化扩展层
├── acceleration/numba/           # 旧 Numba 导入路径兼容层
├── data_io/                      # VTK 和历史结果输出；避免与标准库 io 冲突
│   ├── legacy_text.py             # 历史二维 TXT 写出
│   └── vtk.py                    # 统一 VTK 写出
├── verification/                 # 制造解及数值误差验证
│   └── legacy_2d.py              # 历史二维制造解和 L2/RMS 误差
└── postprocessing/               # 场恢复、误差及收敛分析扩展层
    ├── fields.py                 # 公共场恢复、位移模和压力
    ├── metrics.py                # 公共场误差、L2/RMS/H1/收敛率统计
    └── legacy_2d.py              # 历史 API 薄包装器
```

`approximation/PD` 与 `approximation/meshfree` 是并列的近似方法族。两者共享
`preprocessing/legacy_2d_geometry.py` 的历史二维网格、Voronoi 体积、邻域表和键状态，
以及 `preprocessing/boundaries.py` 的纯 NumPy 边界分类和自由度编排；不互相导入。
`approximation/legacy_2d.py` 目前保留状态兼容层和旧 API 转发；Jacobian 稀疏模式、
约束与求解循环位于 `solvers/legacy_2d.py`，制造解和 L2/RMS 误差位于
`verification/legacy_2d.py`，公共场处理和统计位于 `postprocessing/fields.py`、
`postprocessing/metrics.py`，历史文本结果导出位于 `data_io/legacy_text.py`。
具体绘图属于对应 benchmark；`postprocessing/legacy_2d.py` 仅通过延迟导入提供旧
绘图和写出 API，因此导入共享层、RKPM 或 PD 不会自动加载 Matplotlib。PD 中用于历史数据出图的
`plot_disp_from_data` 现已转发至 `benchmark/legacy_2d_plotting.py`；旧入口保留仅用于兼容。

旧版入口正在分阶段弃用：新 benchmark 应直接调用
`postprocessing.metrics.displacement_error_metrics` 和
`data_io.legacy_text.write_legacy_2d_results`。`eval_L2_error_disp`、
`eval_RMS_error_disp`、`eval_H1_error_disp` 与 `save_data_to_file` 暂时仅作为
兼容包装器保留；在历史算例和测试完成迁移后再删除。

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

TL/UL assembler 遵守相同边界。尚未改造为 typed model 的历史算例只能通过
`assemble.legacy_adapters` 转换；adapter 之外的 assembler 不允许访问
`rkpm_*`、`integration_*` 等历史对象属性。底层矩阵 kernel 仍保留数组参数，
但它们是 assembler 内部算法接口，不是 `ComputationalModel → Approximation →
Assembly → Solver` 主流程的数据入口。

## 公共导入

顶层 `src/hyperelastic.py` 和 `src/updated_lagrangian.py` 兼容聚合模块已删除。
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
因此当前线性主流程为 `ComputationalModel → RKPM2D → typed Assembly →
LinearSystemSolver`，而 `solvers/legacy_2d.py` 只保留旧 API 兼容用途。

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
nodal_coefficients = result.field
```

`LinearAnalysisResult` 同时保留 `model`、`approximation`、`system` 和 `solution`，
便于后处理和数值诊断，不要求 assembler 或 solver 持有可变的宿主对象。边界执行
方式可选：

- `lagrange`（默认）：按 RKPM 重构场精确施加 Dirichlet 条件；
- `penalty`：使用相同的重构约束，并要求给出正的 `penalty_parameter`；
- `direct`：直接约束系数自由度，只适用于插值型近似或明确的系数/ghost 约束；
- `none`：不从 model 创建边界约束，仍可传入额外 `FixedDofConstraints`。

RKPM 的 `lagrange` 和 `penalty` 模式要求近似数据在 `model.nodes` 上按相同顺序
求值，入口会主动检查这一不变量，避免把积分点数据误当成边界重构数据。

基础模块应使用功能路径，避免跨层循环依赖：

```python
from core.tensor import stress_to_voigt
from preprocessing.readers import read_mesh
from approximation import ShapeFunctionData
```

## 从原 `common` 目录的迁移

| 原位置 | 新位置 |
|---|---|
| `common/nsni_pd_libs.py` | `approximation/PD/legacy.py` + `approximation/legacy_2d.py` |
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
