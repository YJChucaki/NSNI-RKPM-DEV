# HEX8 / H8R1 开发计划

更新：2026-09-29。状态：P0–P3 已完成；P4 尚未开始。

## 1. 结论与范围

现有框架可以接入 HEX8。模型、网格、积分规则、形函数存储、线性代数求解器已有可复用基础；需要新增有限元近似和选择性积分装配，不能只把当前 RKPM 的 Gauss 阶数改为 1。

本计划暂将 H8R1 定义为三线性八节点六面体、每节点三个平移自由度，偏量项使用 2×2×2 Gauss 积分，体积项使用中心 1 点 Gauss 积分。该名称的具体含义应以用户指定的论文或程序约定为准。本方案不将其解释为全部刚度单点积分加沙漏控制。

默认交付顺序：三维小变形各向同性线弹性 → 有限变形解耦 Neo-Hookean → J2 弹塑性。首个可验收版本同时提供 HEX8 全积分与 H8R1；如果首版需要非线性，应把对应后续阶段并入验收范围。

## 2. 当前代码依据

| 层次 | 当前实现 | 判断与必要工作 |
|---|---|---|
| 模型 | `src/core/model.py:ComputationalModel`，`src/preprocessing/model_builder.py:build_model` | 已保留节点、CellBlock、约束及积分数据；可以直接复用。 |
| 网格 | `src/preprocessing/mesh.py`，`src/preprocessing/readers/gmsh.py`，`src/preprocessing/readers/gmsh_api.py` | P0 已提供 Gmsh API 的 HEX8 节点/单元标签映射与参考积分规则读取；边界物理组仍沿用现有 reader，待其 typed surface 合同完善后接入。 |
| Gauss 积分 | `src/preprocessing/gauss_integration.py`，`src/integration/background_cells.py`，`src/integration/selective.py` | 已支持 HEX8 几何映射及 Gauss 点；P0 已增加 8+1 双通道结构合同，标准参考规则由 Gmsh 读取层验证。 |
| 形函数 | `src/approximation/base.py`，`src/approximation/result.py`，`src/approximation/fem/hex8.py` | P1 已实现标准三线性形函数、物理梯度、已知参考点求值及几何质量检查。 |
| 线弹性材料 | `src/materials/linear_elastic.py` | P0 已在材料模型中实现工程 Voigt 下的显式偏量/体积分解。 |
| 装配 | `src/assemble/elasticity.py`，`src/assemble/fem_elasticity.py` | P2.1 已增加独立 HEX8 入口，复用三维 B 矩阵及稀疏装配核心，并严格校验积分点、单元及连接关系顺序。 |
| 分析与求解 | `src/analysis/linear.py`，`src/solvers/linear.py`，`src/solvers/constraints.py` | 复用 `LinearSystem`、代数求解、直接自由度约束；HEX8 使用 `boundary_enforcement="direct"`，不能沿用默认 RKPM 的 lagrange 路径。 |
| 面载荷 | `src/assemble/boundary_load.py` | 目前只支持二维线边界，需新增三维 QUAD4 面力积分。 |
| 输出 | `src/data_io/vtk.py:write_point_data_vtu_3d` | 已支持 hexahedron 拓扑；需要新增单元压力/积分点应力输出，避免把原始不连续场强行转换为节点连续场。 |
| 非线性 | `src/materials/neo_hookean.py`，`src/assemble/hyperelastic.py`，`src/assemble/finite_strain_plasticity.py` | 解耦 Neo-Hookean 已提供分项响应，但装配器仍依赖 RKPM 数据；有限应变 J2 还需独立核实状态和本构分解，不能直接复用稳定化通道充当 SRI。 |

CodeGraph 已先行查询，但当前索引仍指向迁移前的 `common/` 等路径，不能定位当前 `src/` 文件；以上依据实际工作区源码核查，未重建索引。

## 3. 首版数学约定

参考单元为 [-1,1]^3，节点顺序与当前 Gauss 映射一致：

```text
1 (-1,-1,-1)   2 (+1,-1,-1)   3 (+1,+1,-1)   4 (-1,+1,-1)
5 (-1,-1,+1)   6 (+1,-1,+1)   7 (+1,+1,+1)   8 (-1,+1,+1)
```

- N_a = (1+ξξ_a)(1+ηη_a)(1+ζζ_a)/8。
- J = ∂x/∂ξ；行存储梯度时 ∇xN = ∇ξN J⁻¹。
- 每单元 24 个自由度，采用现有节点优先排列。
- 工程应变顺序为 [εxx, εyy, εzz, γxy, γyz, γxz]，与现有材料/B 矩阵一致。
- m = [1,1,1,0,0,0]ᵀ；Dvol = κ m mᵀ；Ddev = D − Dvol。

全积分基线：

```text
Ke(full) = Σ(q=1..8) Bqᵀ D Bq wq det(Jq)
```

H8R1：

```text
Ke(sri) = Σ(q=1..8) Bqᵀ Ddev Bq wq det(Jq)
          + B0ᵀ Dvol B0 × 8 det(J0)
```

此处 J 是几何映射 Jacobian；有限变形扩展中的 det(F) 另行命名。已有物理积分权重包含 det(J)，装配时不能重复乘 Jacobian。

体力采用完整八点规则；三维面力采用 2×2 面积分。不能把体力加到两个刚度通道中而重复积分。

首版限制为有限正体积模量、ν < 0.5。可研究近不可压缩极限，但不承诺纯位移形式精确求解完全不可压缩约束。

## 4. 数据与接口设计

P0 已建立以下模块边界；后续阶段在这些边界内实现：

```text
src/approximation/fem/__init__.py
src/approximation/fem/hex8.py           # 模型派生拓扑及 FEM 求值合同
src/core/elements.py                    # 共享 HEX8 参考节点约定
src/preprocessing/readers/gmsh_api.py  # Gmsh API HEX8 网格与参考规则适配
src/integration/selective.py            # full / volumetric 两套规则及同单元关联
src/assemble/fem_elasticity.py         # LinearElasticHEX8Assembler
tests/test_hex8_contracts.py
tests/test_hex8.py
tests/test_hex8_assembly.py
tests/test_hex8_sri.py
tests/test_hex8_analysis.py
benchmark/hex8_sri/                   # 基线、近不可压缩及畸变研究
```

优先复用 `GaussIntegrationData` 与 `ShapeFunctionData`。选择性积分对象只作为显式装配配置，持有 full、volumetric 两套数据，并校验它们来自相同有序单元连接关系；首版不必扩展所有 `IntegrationScheme` 分派。

Gmsh 读取入口仅接受所有体单元均为一阶 HEX8 的模型，拒绝混合体单元和高阶体单元；
允许模型包含低维边界单元，但此入口不提取边界物理组。仅保留 HEX8 使用的节点。
返回的 `node_tags[i]` 对应 `mesh.points[i]`，`element_tags[e]` 对应连接关系及积分单元 `e`。
`reference_rules` 保留生成物理积分数据时的参考点顺序；P1 应直接使用这些参考点，
配合各通道的 `cell_point_offsets` 展开，不能重新生成规则后假定点序相同。

标准参考规则在 `GmshHex8ReferenceRules` 中校验：完整规则为 ±1/√3 的八种组合，
每点权重为 1；体积规则为原点、权重为 8。允许点序置换但不改变返回点序。
`Hex8SelectiveIntegrationData` 只检查物理规则的结构配对、点的互异性和中心一致性；
直接构造时调用者应提供经过验证的规则。单凭物理点不能证明积分精度或几何有效性。

`model.integration_data` 保留全积分规则供统一分析和体力使用；assembler 明确接收中心积分的规则与形函数数据。禁止在装配过程中替换 model.integration_data，或将两套点简单拼成一套总本构积分。

FEM 近似数据必须保存单元归属和参考坐标。每个积分点的 supports 就是所属单元的八个节点；不能把 RKPM 中独立背景网格的几何节点编号自动当成 FEM 自由度编号。多个 CellBlock、筛选 cell_set 和边界单元混排时保留编号映射。

先实现按单元已知参考点的求值，不引入全局点定位。首版可通过 `LinearAnalysis.solve(approximation, system)` 完成求解；若接入 `run()`，需要显式识别积分点序列与所属单元，不依赖浮点坐标猜测。任意物理点求值、界面梯度左右侧选择可后续扩展。

梯度只需求一阶，不为套用 RKPM 稳定化接口增加 Hessian。复用现有 B 矩阵、稀疏 COO→CSR 流程和结果类型；确有重复时才提取公共小算子。

## 5. 分阶段实施与验收

### P0：冻结公式与合同

交付：H8R1 数学定义、节点顺序、自由度/Voigt 排列、两套积分数据对应关系、适用网格范围。

验收：明确 center-point SRI 与 B̄/F̄、全项单点积分的区别；若用户提供 H8R1 原始定义，先与之对齐。

状态：已完成本轮合同收尾验收。预处理层通过 Gmsh API 读取 element type 5 的
节点、连接关系、`Gauss2` 八点规则及 `Gauss0` 中心规则，并映射为内部零基节点；
该层通过 `getJacobians()` 拒绝非正几何 Jacobian，并生成带物理权重的两套规则。
FEM 合同层从 `ComputationalModel.cells` 派生拓扑，只保存局部坐标、单元归属、
形函数值和物理梯度；新增拓扑、求值坐标、标签及参考规则数组复制输入后再设为只读，
复用的 MeshData、BackgroundCell 数组仍遵循既有框架约定。
`Hex8SelectiveIntegrationData` 强制同一有序连接关系上的每单元 8 点与 1 点规则，
并验证中心点与完整规则的中心一致；容差按局部尺度并加浮点舍入补偿设置，
避免随全局平移放大。它有意不实现单一 `IntegrationScheme`。
偏量/体积矩阵作为材料属性直接构造，避免大体积模量下的消减误差。合同、现有
积分、预处理、线弹性材料、Gauss 装配、架构边界及分析共 87 项测试通过。
既有三维 Gauss 映射与新适配器共用 `core.elements.HEX8_REFERENCE_NODES`。

### P1：HEX8 几何与近似

交付：标准八节点形函数与物理梯度、FEM 近似数据、结构化 HEX8 小网格及已有 Gmsh 输入接入。

验收：节点 Kronecker 性质、ΣNa=1、Σ∇Na=0、坐标与仿射位移再现；规则/斜平行六面体及畸变单元映射；单元索引与积分点 offsets 一致。

状态：已完成。`Hex8.evaluate_reference()` 按已知单元参考坐标求值；省略
`element_indices` 时将一套规则按单元主序展开，显式给出时支持各单元不同局部点。
返回结果复用 `ShapeFunctionData`，其中梯度为物理梯度。结构化 HEX8 网格生成器
提供规范连接关系和六个边界节点集。已有 Gmsh 入口返回的 `reference_rules` 可直接
驱动求值，并与物理积分点顺序一致。

几何检查覆盖请求点、中心和八个角点，拒绝非正 Jacobian、相对退化及超过默认
`1e12` 条件数的映射，错误包含模型单元号和参考位置。验收覆盖 Kronecker 性质、
单位分解、梯度和为零、仿射标量场与坐标再现、非仿射畸变单元、多单元 offsets、
倒置及病态单元。有限采样仍不是单元内部处处正 Jacobian 的严格数学证明。

现有 `_map_tensor` 使用 abs(detJ)，不能原样作为 FEM 网格有效性检查。FEM 路径应检查有符号 detJ、退化和条件数，报告具体单元/采样点。至少检查全积分点、中心和角点；有限采样不是单元内部处处正 Jacobian 的严格证明，强畸变支持范围须单独说明。

### P2：标准 HEX8 全积分端到端基线

交付：线弹性装配、体力、直接 Dirichlet 约束、反力、三维 QUAD4 面牵引/固定参考面压力、位移与应力输出。

验收：24×24 单元刚度对称性；规则单元恰有 6 个刚体零模态；拉伸、纯剪切、静水加载的解析响应；多单元常应变 patch test；总外力与反力、合力矩平衡。全积分畸变 patch test 作为后续对照。

#### P2.1：全积分刚度基线

状态：已完成。`LinearElasticHex8Assembler` 接受 P1 求值结果和模型上的完整
Gauss 规则，检查物理积分坐标、点序、单元序及连接关系后，复用现有工程 Voigt
B 矩阵和 COO→CSR 装配核心。验收覆盖 24×24 对称刚度、六个刚体模态、仿射位移能量一致性、
2×2×2 多单元常应变 patch 的内部残差及全局合力平衡。

2026-09-29 审查修复：全积分入口要求每单元标准八点规则，允许一致的点序置换；
物理权重须与当前模型几何的 det(J) 对应。核对当前模型连接关系、全局单元编号、
映射坐标、形函数和物理梯度，并在 assemble() 时重新校验，拒绝网格修改后的过期数据。
结构化网格的边界集改由整数网格索引生成，避免小尺度或单位变换引起边界误判。
P2.2 在此基线上加入载荷、反力和结果输出；共享形函数算子及几何检查计算复用仍可在
性能剖析确认收益后再做，当前不额外引入公式层。

#### P2.2：载荷、约束与输出

状态：已完成。体力从 `model.loads` 读取并只使用完整八点规则积分；QUAD4 面牵引
和参考面压力由 `assemble_boundary_load()` 以 2×2 面积分组装，压力方向由唯一相邻
HEX8 确定，不依赖面节点方向。结构化网格可通过 `include_boundary_faces=True` 生成
六组 QUAD4 面。附加面力由装配器 `assemble(external_force=...)` 合并。

直接 Dirichlet 路径复用 `LinearAnalysis.solve()` 和现有约束消元；
`LinearAnalysisResult.reaction_field` 返回节点优先的 `K u-f`，自由自由度上的数值为
求解残差。验收算例以单位立方体常牵引复现单轴应力解析位移，并检查反力合力与
合力矩。`evaluate_fields()` 输出八点应变/应力、单元应力与压力及明确标注为单元
平均后的节点绘图场。`write_hex8_linear_result_vtu()` 写出 HEX8 拓扑、节点位移/
压力/应力以及原生单元压力/应力。

三维压力法向由面几何及唯一相邻体单元确定，不能仅依赖面节点顺序。首版只处理参考构形给定载荷；随动压力的载荷切线留给非线性阶段。

### P3：H8R1 选择性积分

交付：Ddev/Dvol 分解、8+1 双通道刚度、单元常值体积应变/压力、与 full 共用算例入口。

验收：D=Ddev+Dvol；偏量与体积能量相加等于离散总能量；刚度与内力/能量数值导数一致；规则及斜平行六面体的刚体模态、patch test 与体积/剪切解析试验。特征值使用尺度归一化，避免近不可压缩条件数造成零模态误判。

状态：已完成。`LinearElasticHex8Assembler` 以 `integration_mode="full"` 或
`"h8r1"` 共用一个入口；H8R1 要求 `LinearElasticIsotropic` 和与模型完整规则配对的
`Hex8SelectiveIntegrationData`。偏量刚度在八点积分，体积刚度在中心一点积分；
体力始终在完整八点规则上且不会进入两个材料通道。每次装配重新校验完整/中心规则、
当前几何、连接关系和物理权重。

后处理在八点保存总应变、偏应力及加回单元压力后的总应力；单元体积应变取中心值，
压力定义为 `p=-kappa*tr(epsilon_center)`，因此压缩为正。验收覆盖规则及斜平行
六面体六个刚体模态、偏量/体积能量、能量方向导数、多单元 patch、静水压缩、
纯剪切、full/H8R1 体力一致性、损坏中心规则拒绝，以及真实 Gmsh 多实体 H8R1 装配。

压力取与中心体积项一致的定义，例如压缩为正时 p=−κ tr(ε0)，在文档和输出中固定符号。八点的偏应力与单元压力分开保留，绘图用节点平均值另行标注。

### P4：可信度与集成

交付：同网格 HEX8-full/H8R1/RKPM 对比、CSV 指标、VTU 结果和运行说明。

算例至少包括：

1. 三维小块 patch、均匀拉伸/剪切/静水加载。
2. 近不可压缩受压块：ν=0.3、0.49、0.499、0.4999，比较位移、反力、压力、能量及网格收敛。
3. 三维悬臂弯曲：区分体积锁死与剪切锁死，不能把体积 SRI 描述为消除所有锁死。
4. 网格畸变扫描：从仿射六面体到非仿射畸变，记录 patch 残差、误差、Jacobian 与谱诊断。

优先使用解析解、制造解或独立高精度参考；与 RKPM 一致只能作为交叉验证，不能单独证明正确。线性等式型检查在良态小模型上可先采用相对 1e−10～1e−8 容差；结构误差阈值必须按算例参考值和网格细化事先确定。

回归覆盖 integration、Gauss assembly、linear analysis、constraints、材料与原 RKPM 算例。先以 NumPy/SciPy 完成可信基线，剖析后再决定是否加入 Numba/Taichi。

## 6. 畸变网格的关键决策

中心一点近似使用 8 det(J0)，一般畸变六面体上不保证等于八点积分所得体积，中心体积应变算子也不等于体积平均算子。因此不能预先承诺中心点 H8R1 通过任意畸变网格上的常应变 patch test。

P4 必须设置决策门：如果应用要求一般畸变网格上的常压力一致性，比较显式 B̄ 变体，采用八点加权体积平均梯度及一致单元体积，独立命名并记录公式；不要静默把 H8R1 改成 B̄ 后继续声称是同一算法。未通过的中心积分方案应限制适用范围或先修订方案再验收。

偏量八点/体积一点与全部项一点不同，首版不预设需要沙漏控制。以单元谱与多单元稳定性检验为准；若出现额外零能模态，先定位公式/几何问题，再决定是否需要独立稳定化方案。

## 7. 非线性扩展

### P5：有限变形超弹性

优先 Total Lagrangian 和具有真实等容/体积能量分解的 `NeoHookean`，两套积分点分别计算 F 与各自材料通道；内力、材料切线、几何切线均必须来自同一离散能量。现有 `PunchNeoHookean` 中用于稳定化的分量不能不加核查地作为 SRI 能量分解。

复用 Newton 和约束逻辑前核对 assembler 返回合同及类型限制；必要时做局部适配。验收包括刚体有限转动客观性、均匀有限变形、残量方向导数、切线一致性、近不可压缩压缩和 Newton 收敛。UL 与随动载荷在 TL 基线通过后扩展。

### P6：J2 弹塑性

先验证 HEX8-full 与现有材料点更新及求解器对接，再加入 SRI。分别检查小应变 J2 与有限应变 J2 是否具有可用于目标公式的体积/偏量分解；不能把线弹性 Ddev/Dvol 的减法直接套到一般算法切线上。

状态必须以单元、积分通道、局部点标识；完整管理 trial/commit/rollback、切步、checkpoint 和塑性耗散。体积通道能否无历史状态，需要由具体本构推导确定，不能机械地给中心点复制八点塑性状态。验收覆盖加载—卸载、塑性不可压缩性、状态回滚、一致切线和网格收敛。

## 8. 完成条件与本次检查范围

首版完成条件是 P0–P4 通过：同一份三维 HEX8 模型可切换 full / H8R1，具有可信载荷、直接约束、位移/反力/应力/压力输出及可重复的验证报告，并明确畸变适用范围。

P0、P1、P2 和 P3 已完成代码与回归测试；P4 尚未开始。
使用标准库 unittest 的相关回归覆盖 HEX8 合同与求值、全积分与 H8R1 装配、载荷、
端到端线性分析、积分规则、预处理、线弹性材料、Gauss 装配、架构边界及既有分析路径。
新增覆盖未使用节点剔除、标签映射、混合/高阶体网格拒绝、错误参考规则、点序置换、
大坐标平移及小尺度中心检查、多 CellBlock 全局编号。真实 Gmsh 4.15.2 测试覆盖
两个体实体（规则及斜平行六面体）、独立节点、双通道点序、积分体积和 offsets；
此测试在无 Gmsh 的环境明确跳过，其他测试不依赖 Gmsh 安装。

复现命令：

```sh
PYTHONPATH=src:tests python3 -m unittest test_fem_gauss test_hex8_contracts test_hex8 test_hex8_assembly test_hex8_sri test_hex8_analysis test_boundary_load test_integration_scheme test_preprocessing test_linear_elastic_material test_gauss_assembly test_architecture_refactoring test_analysis
```

以上 132 项相关测试通过，新增覆盖三维体力与面力、压力方向、载荷合力/合力矩、
直接约束与反力、VTU 节点/单元场、H8R1 刚体模态、能量分解与方向导数、
常应变 patch、静水压力符号、纯剪切、损坏中心规则拒绝及 full/H8R1 体力一致性。
过期几何/拓扑/梯度、构造后网格变更、合法点序置换和跨尺度边界集也保持回归覆盖。
真实 Gmsh 多实体测试已延伸到求值、全积分和 H8R1 装配。
此前完整测试集另运行 343 项，其中 9 项因工作区 benchmark
接口不一致、积分点不匹配及未安装 Numba/Taichi 可选后端而报错；错误堆栈不经过
本次 HEX8 模块。P4 的 full/H8R1/RKPM 系统对比、收敛报告和一般畸变决策尚未执行。

参考：DIANA 官方文档对常体积应变、选择性缩减积分和增强应变选项的说明：
https://manuals.dianafea.com/d111/en/1569861-1570112-element-types.html

参考：Altair 官方文档区分八节点全/缩减积分单元与带沙漏稳定化的单元：
https://help.altair.com/hwsolvers/rad/topics/solvers/rad/theory_element_library_solid_hexahedron_r.htm

这些资料支持术语与方法区分，并不用于认定用户所称 H8R1 的唯一命名定义。


## 9. 高斯积分共享流程重构

已将 HEX8 专属流水线收敛为单元定义、共享求值与通道配置：

- `approximation/fem/elements.py`：`ElementDefinition` 提供参考节点、中心和形函数。
  内置 `HEX8` 和 `TET4`；节点顺序仍属于单元定义。
- `approximation/fem/evaluation.py`：`FiniteElement` 共用拓扑、等参映射、Jacobian、
  物理梯度和 `FiniteElementApproximationData`。`Hex8` 是默认选用 HEX8 定义的兼容入口。
- `approximation/fem/validation.py`：统一验证当前网格、求值数据和物理权重，完整和
  中心通道都验证梯度。装配层不再自行实现 HEX8 形函数及几何计算。
- `assemble/elasticity.py`：`assemble_elasticity` 是已有 B 矩阵/稀疏装配核心的中性名称；
  原 `assemble_rkpm_elasticity` 名称保留别名。`assemble_model_body_force` 接受共享求值
  接口，HEX8 和 RKPM 不再各自实现节点载荷密度插值。
- `LinearElasticGaussAssembler` 对每个 `GaussElasticityChannel` 求和；通道包含求值结果、
  物理积分规则、参考权重及材料矩阵。参考权重必须按全部求值点展开，顺序一致。
- `Hex8SelectiveIntegrationData` 同时提供 H8R1 的偏量/体积规则配置；可直接传给通用
  装配器。`LinearElasticHex8Assembler` 仅兼容旧构造参数，并保留其标准八点合同。
- `LinearElasticFields` 与 `write_fem_linear_result_vtu` 共用场恢复与三维实体输出；
  原 HEX8 名称为兼容别名。

全积分示例（`reference_weights` 为每个物理积分点对应的参考权重）：

```python
approximation = FiniteElement(element=HEX8).evaluate_reference(model, reference_points)
assembler = LinearElasticGaussAssembler(
    model, approximation, material,
    reference_weights=np.tile(reference_weights, approximation.topology.element_count),
)
```

H8R1 使用同一入口：

```python
config = Hex8SelectiveIntegrationData(full_rule, center_rule)
assembler = LinearElasticGaussAssembler(
    model, approximation, material, integration_config=config,
)
```

本轮验证 TET4 与 HEX8 共用求值、体力、刚度和场恢复，并验证 HEX8 三阶全积分、旧入口
等价性、中心梯度损坏拒绝和参考权重所有权。能量方向导数测试改为由积分点应变/应力及
中心体积应变直接积分能量，不再用同一个刚度矩阵构造被验证能量。

当前高层装配和场输出范围为三维实体位移型线弹性，同一次求值使用一种单元定义；
二维平面应力/应变、混合单元模型和任意两套非重合多点通道的应力投影尚未实现。
三维边界载荷仍限于 QUAD4/HEX8 邻接关系，不代表本轮已经支持 TET4 的三角形压力面。
全积分允许显式指定规则，规则本身的秩与精度由调用方选定；H8R1 配置仍严格限制为 8+1。
