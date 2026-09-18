# NSNI-RKPM-DEV 程序架构与维护边界

> 更新日期：2026-09-11。本文说明当前代码组织、TL/UL 隔离关系、计算数据流、并行方式、输出链路和维护约束。本轮变更摘要见 [`ARCHITECTURE_CHANGES_20260911.md`](ARCHITECTURE_CHANGES_20260911.md)。

## 1. 总体架构

本项目是研究型 Python 仓库，尚未安装为正式包。整体由“公共数值核心、方法/公式层、算例应用层、后处理层、测试层”组成。

```text
NSNI-RKPM-DEV/
├── src/                              # 按功能分层的公共计算力学源码
│   ├── preprocessing/                # 网格/点云读取、模型构建和邻域搜索
│   ├── approximation/                # 形函数接口；meshfree 为其中一种近似族
│   ├── materials/                    # 材料本构
│   ├── formulations/                 # TL/UL 运动学和弱式定义
│   ├── assemble/                     # 四类问题的公共 K/f 装配
│   ├── solvers/                      # Newton 与载荷控制
│   ├── integration/                  # 数值积分和稳定化扩展
│   ├── data_io/                      # VTK 与结果输出
│   └── postprocessing/               # 场恢复、误差和收敛分析
├── benchmark/                        # 所有可执行算例、专项验证和收敛研究
│   ├── sin-cos/                      # 二维制造解
│   ├── cantilever/                   # 二维线弹性悬臂梁
│   ├── driven-cavity/                # 二维驱动腔边界算例
│   ├── patch-test/                   # 多项式 Patch Test
│   ├── shape-function-consistency/   # 形函数一致性检查
│   ├── incompressible-block-3d/      # 三维小变形块体算例
│   ├── cantilever_hyperelastic/      # TL 超弹性悬臂梁
│   ├── cook_membrane_hyperelastic/   # TL Cook membrane
│   ├── cook_membrane_updated_lagrangian/ # UL Cook membrane
│   ├── punch_hyperelastic/           # TL 三维 punch
│   ├── punch_updated_lagrangian_full/ # UL 三维 punch 全模型
│   └── twist_updated_lagrangian/     # UL 方柱扭转
├── tests/                            # 公共源码回归测试
└── docs/                             # 架构、功能和交接文档
```

benchmark/sin-cos/ 内部按职责保持五个目录：main/ 保存计算入口和算例回归测试，
plot/ 保存只读结果分析与绘图，result/ 保存历史数值结果及生成的图像，msh/ 保存
Gmsh 网格资产，generate_mesh/ 保存 Gmsh API 网格生成器。主 RKPM 流程默认写入
result/；网格生成器目前独立于结构化点云求解入口，后续可在输入层增加 .msh 读取而
不改变算例目录职责边界。

## 2. 不可破坏的公式边界

### 2.1 Total Lagrangian 链路

TL 公共核心位于 `src/formulations/hyperelastic/`，应用包括：

- `benchmark/punch_hyperelastic/`。

原二维 cantilever/Cook runner 依赖已删除的状态型构造器，仅作为历史算例资产保留，
不再属于受支持入口；二维 TL 新入口必须使用 typed model/approximation。

其典型未知量和弱式在参考构形中表达，使用 Green-Lagrange 应变、PK2 应力、材料刚度和几何刚度。

### 2.2 Updated Lagrangian 链路

UL 公共核心位于 `src/formulations/updated_lagrangian/`，应用包括：

- `benchmark/cook_membrane_updated_lagrangian/`；
- `benchmark/punch_updated_lagrangian_full/`；
- `benchmark/twist_updated_lagrangian/`。

UL 在每次 Newton 迭代更新当前构形空间梯度，内部残量以 Cauchy 应力和当前体积表达。

### 2.3 隔离规则

- `src/formulations/hyperelastic/` 和 `src/formulations/updated_lagrangian/` 不互相导入。
- UL 应用不导入 TL 组装器，TL 应用也不借用 UL 求解状态。
- 两套 Cook 和两套 punch 使用不同目录和输出根目录。
- 公共 RKPM 几何数据可以被两套公式适配，但材料、残量、切线和 Newton 类型不得混用。
- 修改一条链路时，不得以复制覆盖另一条链路作为临时方案。

## 3. 二维小变形 RKPM

### 3.1 类关系

现代二维 RKPM 以无状态 `RKPM2D` 为近似入口：

```text
ComputationalModel
└── RKPM2D.evaluate -> RkpmApproximationData
    └── LinearElasticRKPMAssembler
        ├── NIRKPM        # stabilization_scale = 0
        ├── NSRKPM        # 完整材料 Taylor/NSNI
        ├── NSRKPMDEV     # 偏量材料 Taylor/NSNI
        └── NSRKPMDEV_PPS # 偏量 Taylor + 压力投影
```

近似、积分、材料、装配、约束和求解不再由一个继承树编排。核函数、完整多项式基、
RKPM 积分胞和稳定化材料通道分别位于 `kernels.py`、`polynomial_basis.py`、
`nodal_cells.py` 和装配配置。方法名是算例层配置，不再对应状态型派生类。

并列的 typed PD 路径位于 `src/approximation/peridynamics.py` 和
`src/assemble/peridynamics.py`。`PD`、`CPDGL`、`NSCPD`、`BAPD`、
`BAPDSYM`、`NSCPDDEV` 均读取 `ComputationalModel`，逐节点保存变长键邻域并返回
`PeridynamicGradientData`。`QSsolver2D` 及全部旧导入转发已删除。

### 3.2 四种离散策略

标准直接节点积分项为：

```text
K_DNI = sum_K V_K B_K^T C B_K
```

- `NIRKPM`：仅标准项；
- `NSRKPM`：Taylor/NSNI 稳定项使用完整材料通道；
- `NSRKPMDEV`：Taylor/NSNI 稳定项仅使用偏量材料通道；
- `NSRKPMDEV_PPS`：在 `NSRKPMDEV` 上增加线性小变形压力投影项。

PPS 的稀疏算子数据流为：

```text
u --D--> theta --K--> p --(I-P)--> Delta p
                              |
K_PPS = G^T diag(tau_I V_I) G,  G = K(I-P)D
```

积分方案由 `IntegrationScheme` 统一描述。`NodalIntegrationData`（直接节点积分，
含归一化一阶/二阶胞矩）与 `GaussIntegrationData`（背景胞 Gauss 点与权重）都会被
`resolve_quadrature` 展开为逐积分点视图 `QuadratureData`，装配器因此把未知数
节点数 `num_nodes` 与积分点数 `num_points` 分开，形函数数据改按积分点索引，
载荷在 `approximation.evaluation_points` 上采样。线性弹性、TL 与 UL 装配器都
接受背景胞 Gauss；稳定化、压力投影、implicit gradient、F-bar、numba/Taichi
后端与 CPD 装配在 Gauss 方案下显式报错，因为它们的胞矩或节点邻域仅对节点积分
有定义。Poisson 的标准算子与源项同样支持背景胞 Gauss
（`assemble_rkpm_poisson_base`、`assemble_gauss_cells_stiffness/load`）。

`P` 是节点 RKPM 标量重构矩阵，`D` 是小应变迹算子，
`tau_I=alpha h_I^2/K`；二维实现以裁剪后的节点积分胞面积定义
`h_I^2=V_I`。该项只在 `Use_linearized_model=True` 时进入总刚度，线性残量为
`R_PPS=K_PPS u`。它没有接入第 2 节的 TL/UL 链路，也没有接入三维小变形基类。

## 4. 三维小变形 RKPM

`benchmark/incompressible-block-3d/rkpm3d_common.py` 中的 `RKPM3DBase` 统一实现三维：

- Cartesian 粒子网格；
- 紧支撑核函数与多项式基；
- 形函数、梯度和 Hessian；
- 中心积分胞及几何矩；
- 三维稀疏刚度、边界约束和结果恢复；
- 再现性、条件数、误差和 VTK 输出。

三个方法类仅传入稳定化模式：

```text
NIRKPM3D     -> none
NSRKPM3D     -> full
NSRKPMDEV3D  -> deviatoric
```

UL 三维 punch 复用 `RKPM3DBase` 提供的参考节点、积分点、支持域、梯度、Hessian 和中心二阶矩，但不使用它的小变形刚度组装。

## 5. 更新拉格朗日公共核心

### 5.1 模块职责

| 模块 | 主要职责 |
| --- | --- |
| `voigt.py` | 二维/三维工程应变与应力 Voigt 转换 |
| `kinematics.py` | 平面应变嵌入、`F`、`F_,a`、`J`、空间梯度和偏量投影 |
| `material.py` | 材料能量、PK2/Cauchy 应力、空间材料响应、切线及其方向导数 |
| `src/assemble/updated_lagrangian.py` | 标准空间残量、稳定化残量和一致全局切线组装 |
| `src/assemble/fbar.py` | 重叠 dilatational domain、参考体积投影和 F-bar 状态 |
| `src/assemble/taichi_updated_lagrangian.py` | Punch/可加性 Neo-Hookean 的统一三维 Taichi 后端 |
| `src/solvers/updated_lagrangian.py` | Newton 选项、直接/罚约束、线性增量、线搜索和迭代历史 |
| `__init__.py` | 对应用层暴露稳定公共接口 |

核心对象关系：

```text
二维/三维 RKPM 参考几何
          │
          ▼
UpdatedLagrangianRKPMAssembler
          │       ├── UpdatedLagrangianNeoHookean ── 可选 FBarDomainSet
          │       └── UpdatedLagrangianPunchNeoHookean
          ▼
UpdatedLagrangianNewtonSolver
          │
          ▼
位移系数 + Newton 历史 + 积分点材料状态
```

### 5.2 每个积分点的状态更新

参考梯度记为 `G_I`，位移系数为 `d_I`。每次迭代执行：

1. 计算 `F = I + sum_I d_I ⊗ G_I` 和 `J=det(F)`；
2. 将参考梯度 push-forward 为当前空间梯度 `g_I=F^{-T}G_I`；
3. 计算材料能量、PK2 应力、Cauchy 应力和材料切线；
4. 组装标准残量 `omega * J * A:sigma`；
5. 按稳定化策略组装完整或仅等容 Taylor 修正；
6. 同时线性化 `J`、空间梯度、应力和高阶稳定化项；
7. 若 `J<=0`，拒绝该试探构形或载荷步。

积分胞形心作为展开点，因此归一化一阶矩为零；中心二阶矩进入高阶修正。NSRKPMDEV 不将近不可压缩的体积刚度带入稳定化通道。

### 5.3 非局部 F-bar 体积通道

Cook membrane 的 `NSRKPMDEV_FBAR` 在每个积分点建立一个允许重叠的参考
dilatational domain，以参考体积权重计算 `Jbar_I=P_IC J_C`。标准等容响应和
DEV Taylor 修正保持局部；体积能改为 `sum_I V_I U(Jbar_I)`，其残量与切线完整
包含投影的一阶、二阶位移导数。F-bar 域不是 RKPM 支持域，也不引入压力自由度。

该路径要求材料实现 `volumetric_response(J)`，目前只支持可加性
`UpdatedLagrangianNeoHookean`，并固定使用 Python 参考后端。Punch 材料的
iso/vol 字段不是能量可加拆分，因此明确拒绝 F-bar。

## 6. UL Cook membrane 应用层

`benchmark/cook_membrane_updated_lagrangian/main/run_cook_membrane.py` 负责：

1. 建立梯形 Cook 几何和中心积分胞；
2. 根据分辨率构造 RKPM 数据；
3. 根据 `--method` 选择稳定化策略；
4. 根据 `--poisson-ratio` 或 `--bulk-modulus` 创建材料；
5. 构造右侧参考 dead traction；
6. 施加直接或罚边界；
7. 以固定载荷增量推进，并在每个步内使用 Newton/Armijo 线搜索；
8. 恢复位移、`J`、Cauchy 应力和压力；
9. 写出单算例结果及多网格收敛数据。

UL Cook 输出默认进入 `benchmark/cook_membrane_updated_lagrangian/result/`，不会写入 TL Cook 的结果目录。方法包括 `NIRKPM`、`NSRKPM`、`NSRKPMDEV` 和 `NSRKPMDEV_FBAR`。

## 7. UL 三维 punch 应用层

### 7.1 几何和离散

活动入口 `benchmark/punch_updated_lagrangian_full/main/run_punch.py` 从 Gmsh
读取完整 Cartesian 网格，经公共 typed model 构造参考节点、中心积分胞和问题
边界。旧 `run_punch_full_ul.py` 只是兼容启动器。level `L` 对应全模型网格：

```text
(L+1) × (L+1) × (L/2+1)
```

例如 level 12 为 `13×13×7=1183` 个节点。模型域为 `[-1,1]×[-1,1]×[-0.5,0.5] mm`，不施加 `x=0` 对称约束。

### 7.2 算例编排

活动 runner 按配置中的方法、网格和压力序列顺序执行：

```text
runner
├── NIRKPM / level L / 压力序列
├── NSRKPM / level L / 压力序列
└── NSRKPMDEV / level L / 压力序列
```

- 同组的压力值顺序计算，前一级解作为后一级初值；
- `CaseConfig` 集中保存材料、边界、Newton、continuation 与装配后端参数；
- 单段 Newton 线性系统默认注入 `PardisoLinearSystemSolver`；
- 结果统一写入 `result/` 下的 `fields.npz`、`summary.json`、Newton CSV 和 VTU。

### 7.3 组装缓存与编译内核

每个方法/网格压力路径开始前构造 `PunchSetup`，持有几何、材料、
`UpdatedLagrangianRKPMAssembler`、边界数据和单位压力载荷。Newton 与续算只替换
位移系数和荷载倍率，不重复计算支持域、局部自由度或边界映射。

`UpdatedLagrangianRKPMAssembler` 初始化时预计算每个积分点的局部自由度，并建立全局 3×3 BSR 块拓扑及其块索引。组装时残量使用连续 NumPy 数组；需要切线时仅将预分配的 BSR `data` 清零并写入新数值，而不是在迭代中构造 Python 三元组列表或重新排序稀疏结构。

对三维 Punch Neo-Hookean，`src/assemble/numba_punch.py` 提供可选 Numba 后端：
支持域、梯度和 Hessian 被打包为连续数组，积分点按 chunk 并行，内核使用线程
私有局部缓冲区，再由 Python 层进行确定性归并。统一的
`taichi_updated_lagrangian.py` 同时支持 Punch 和 twist 所用的可加性
Neo-Hookean，并在设备端组装标准项及 full/isochoric 解析稳定化切线。后端由
`assembly_backend` 显式选择。

### 7.4 后处理数据流

```text
积分点位移/应力/J
        │
        ├── p = -tr(sigma)/3
        │
        ▼
边界节点投影到最近积分层
        │
        ▼
规则网格三线性插值
        │
        ├── 变形外表面 PNG（各自 colorbar）
        └── 参考 STRUCTURED_GRID VTK 点字段
```

Newton 离散残差达到容限后、进入上述后处理之前，还会计算控制体棱点及节点间子单元中心的 `det(F)`，并检查约束切线的零点附近谱。积分点外负 `J` 仅写入 `state_validation_warnings`，不改变 Newton 收敛状态、不阻断 summary/云图/VTK 和后续荷载初值；只有超过容限的负切线模态仍会拒绝状态。积分点本构处仍要求 `J>0`，因为 Punch Neo-Hookean 含 `log(J)`。

PNG 使用 `nodes + displacement` 作为绘图表面；VTK 使用参考节点作为 `POINTS`，并保存位移矢量，以便 ParaView 正确执行 `Warp By Vector`。

## 8. UL 方柱扭转与时间序列

`main/run_twist.py` 使用罚矩阵约束底面和旋转顶面的 RKPM 重构位移。顶面目标值随
`theta=lambda*2*pi` 更新；自适应求解器只把已满足 Newton 容限的状态加入
`load_states`。完成求解后，每个状态经过如下数据流：

```text
收敛位移系数 + load factor
          │
          ├── RKPM 节点位移重构
          ├── 积分点 Cauchy 应力与 p=-tr(sigma)/3
          └── 规则网格插值得到节点压力/应力
                         │
                         ▼
              load_step_fields.npz
                         │
                         ▼
             export_twist_vtk_series.py
                 ├── twist_XXXX.vtk
                 ├── load_step_manifest.csv
                 └── twist_series.pvd
```

NPZ 包含零荷载帧和所有已接受步的真实节点场，是后续重复导出的权威数据源。
PVD 使用扭转角（度）作为时间值。导出器不导入求解器，也不重新计算 Newton。
旧 `results_360deg` 没有该 NPZ，只有最终场和标量历史，不能逆推出中间平衡解。

## 9. VTK 架构

公共接口位于 `src/data_io/vtk.py`：

- `write_point_data_vtk()`：二维 structured/unstructured 点数据；
- `write_point_data_vtk_3d()`：三维 Cartesian `STRUCTURED_GRID`；
- `write_point_data_vtu_3d()`：三维 `UNSTRUCTURED_GRID`，可写真实单元拓扑；
- `validate_vtk()`：验证网格和必要字段标记。

二维导出器直接读取算例目录中的 `nodes.txt`、`disp.txt` 和 `pressure.txt`。
规则粒子按 x-fastest 顺序写成 `STRUCTURED_GRID`，扰动粒子使用 Delaunay
三角化；点字段统一命名为 `displacement`、`displacement_magnitude` 和
`hydrostatic_pressure`。目录解析已兼容带 `uniform/nonuniform` 段的 cantilever
命名以及 `NSRKPMDEV_PPS`。

三维 punch 和 twist 都不复制底层 VTK 写出代码，而是把参考节点、节点位移、
节点压力、节点六分量 Cauchy 应力及可选 `CellBlock` 传入公共接口。VTU 接口在
提供 connectivity 时写出真实 tetra/hexa 等拓扑；未提供时保留 `VTK_VERTEX`
点云兼容模式。twist 的独立导出模块只负责归档校验、连续命名、manifest 和 PVD。

## 10. 结果目录和可追溯性

每个非线性算例目录至少应保存：

```text
nodes / integration_points
displacement_coefficients / reconstructed displacement
integration displacement / pressure / Cauchy stress / J
surface pressure / surface Cauchy stress（需要时）
newton_history.csv
summary.json
PNG/PDF/VTK 后处理文件
```

twist 还应保存 `load_step_fields.npz`。存在该归档时，`vtk_load_steps/` 可删除后重新导出；归档本身不能用最终 TXT 或 `torque_twist_history.csv` 替代。

三维 punch 目录名编码方法、level、网格、压力和边界方式。汇总程序只读取 `summary.json`，因此不应手工复制 summary 到参数不一致的目录。

## 11. 测试架构

`tests/` 中与本次工作直接相关的测试包括：

- `test_updated_lagrangian.py`：二维材料、空间残量、稳定化和方向切线；
- `test_updated_lagrangian_3d.py`：三维材料、偏量投影和三维组装切线；
- `test_cook_membrane_updated_lagrangian.py`：Cook 几何、载荷和边界；
- `test_punch_full_ul.py`：全模型体积、RKPM 再现、载荷合力、边界、并行分组、压力/张量投影和 common VTK 写出。
- `test_twist_updated_lagrangian.py`：方柱几何、360° 顶面位移、非齐次直接边界求解器路径，以及逐步场 NPZ/VTK/PVD 的往返校验。正式 twist 算例本身使用罚约束。
- `test_fbar.py`：重叠域构造、体积能梯度、完整一致切线、刚体旋转和压力等效散射。
- `test_preprocessing.py`：二维/三维节点控制体、体积与几何矩、特征边长。
- `benchmark/sin-cos/main/test_nsrkpmdev.py`：二维 RKPM 再现、PPS 对称半正定性、仿射
  patch 一致性、独立缩放开关和线性求解。

旧二维和三维小变形测试分别保留在各算例目录。2026-09-11 将
`tests/test_*.py` 按文件放入独立进程执行，共 24 个模块、210 项测试全部通过。

## 12. 维护时的影响范围

| 修改位置 | 必须复核的范围 |
| --- | --- |
| `src/materials/updated_lagrangian.py` | 二维/三维材料测试、Cook、punch、F-bar 体积响应 |
| `src/assemble/updated_lagrangian.py` / `fbar.py` | 局部/非局部方向切线、Newton 收敛、最小 `J` |
| `src/preprocessing/nodal_integration.py` | tri/quad/tet/hex 控制体、Cook、twist |
| `src/solvers/updated_lagrangian.py` | 所有 UL 算例的残差历史和载荷续算 |
| `src/approximation/meshfree/rkpm2d.py` / `src/assemble/elasticity.py` | 二维小变形三种基线、PPS patch test、cantilever 收敛 |
| `src/materials/j2_saturation.py` | 材料点测试、一致切线有限差分、结构级材料交接 |
| `src/assemble/small_strain_plasticity.py` | 小变形 J2 内力/切线装配、切线/内力有限差分一致性 |
| `src/solvers/small_strain_plasticity.py` | 荷载步、残差史、committed state 完整性、荷载步敏感性 |
| `rkpm3d_common.py` | 三维小变形测试和 punch 全模型几何基类 |
| `src/data_io/vtk.py` | 二维 RKPM、三维块、punch 和 twist 时间序列 VTK |
| `export_twist_vtk_series.py` | twist NPZ schema、manifest、PVD 和所有逐步 VTK |
| Cook/punch/twist 应用脚本 | 对应算例、汇总脚本和结果 schema |

维护提交前应检查：公式边界未串线、测试通过、结果目录未覆盖、压力符号一致、VTK 字段可读、文档命令可运行。

## 13. 当前技术边界

- 已采用 `pyproject.toml` 和 `src` 标准包布局；历史独立算例为了
  支持直接执行，仍临时将仓库 `src` 加入 `sys.path`。
- `QSsolver2D`、旧二维状态数组、旧 Jacobian/求解循环和旧导入转发已删除；
  节点、积分、载荷与边界统一由 `ComputationalModel` 表达。
- 二维 RKPM 与 PD 均已拆分为近似数据、装配和分析三层；方法配置不再通过继承树表达。
- 高阶稳定化和密集支持域在细网格下计算/内存成本较高。
- 多进程能并行方法或网格组，但单个大算例仍主要是单进程稀疏组装与直接求解。
- 结果目录较大，Git 跟踪策略尚未统一；删除前必须区分临时缓存和验证基准。
- 旧 `benchmark/twist_updated_lagrangian/results_360deg/` 未持久化逐步场，精确动画需要重新完成正式求解。
- `NSRKPMDEV_PPS` 仍仅属于二维小变形；UL Cook 的
  `NSRKPMDEV_FBAR` 是独立的有限变形体积投影方法，不得共享参数或结果标签。
- F-bar 非局部体积切线当前仅有 Python 参考后端；Numba/Taichi 只覆盖局部 UL
  装配路径。
