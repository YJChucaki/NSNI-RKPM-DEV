# NSNI-RKPM-DEV 开发进度

> 更新日期：2026-09-20。本文只记录当前代码能力、已验证范围和仍待处理事项；
> 具体接口与运行方法分别以 `SOURCE_LAYOUT.md` 和 `PROGRAM_FUNCTIONS.md` 为准。

## 当前状态

公共源码已经收敛到 `src` 的 typed 分层：模型、积分、近似、材料、装配、约束、
求解和输出之间使用明确的数据对象。线性、小变形塑性、TL/UL 超弹性和有限应变
塑性均有独立求解链；可选 Numba、Taichi 和 PARDISO 依赖保持按需导入。

`LinearAnalysis` 已能编排线性近似、装配、边界重构和求解，但当前正式 benchmark
尚未全面迁移。sin-cos 只复用 `LinearAnalysisResult`，仍手工串联装配和求解；
非线性问题由各 Newton solver 管理载荷步、线搜索和状态提交，不经过线性分析入口。

## 已完成的主要工作

### 公共数据与求解边界

- `ShapeFunctionData` 使用 `offsets + flat_*` 连续池保存支持域及各阶导数，并保留
  逐点只读视图兼容现有 Python 装配代码。
- `QuadratureData` 保留背景胞到积分点的 offsets，Gauss 与节点积分使用统一逐点视图。
- 线性与非线性约束的位移语义已经明确：常量表示实际值，随载荷变化的值使用回调；
  线性幅值通过 `load_scaled_displacement` 显式表达。
- 线性求解器共用 Jacobi 平衡和残差诊断逻辑，SciPy、MINRES、PARDISO 与 Taichi
  后端仍保持各自求解实现。

### 材料、装配与几何公共实现

- 小变形线性硬化与饱和硬化 J2 模型共用状态校验、复制和后处理实现，同时保留
  原有状态类型与导入路径。
- 节点积分和 meshfree Voronoi 使用同一套二维多边形矩公式，各自保留原有退化
  多边形处理策略。
- UL 装配的后端选择、连续支撑池和 Taichi/Numba 数据通道已统一；公共边界载荷
  装配与 VTK 输出职责已从 benchmark 脚本中下沉。

### 有限应变弹塑性

- 已实现三维及二维平面应变 Hencky J2 材料、乘法塑性状态、材料点解析切线与
  客观性检查。
- 已实现参考 `P-F` 与空间 Cauchy 弱式、背景 Gauss 积分、直接节点积分 NIRKPM、
  状态安全 Newton、失败切步、checkpoint 和续算。
- `NSRKPM`、`NSRKPMDEV` 已完成 V3b-NS 的首个可审计实现：固定节点胞矩的
  moment-matched Taylor 子点、每子点独立 `Cp_inv/eqp` 历史、解析材料切线、
  NSRKPM 全应力通道和 NSRKPMDEV 等容通道均已接入。状态布局标识为
  `ns-subcell-v1`，checkpoint 会按子点数量和方法元数据拒绝旧节点状态。
  稳定化参数通过子点协方差缩放控制；刚体/仿射再现、方向切线、通道差异、
  状态安全和非比例加载 benchmark 已有回归覆盖。设计决策和适用范围见
  `docs/FINITE_STRAIN_NS_DESIGN.md`。
- V4 编译后端已接入：Numba 材料点 kernel、NIRKPM/NSRKPM/NSRKPMDEV 的
  参考弱式收缩和 Taichi CPU/CUDA 材料点入口均已实现。Numba 已完成材料点、
  装配和完整 Newton 路径等价验证；Taichi 已完成 CPU 材料点应力、状态和
  切线验证，CUDA 仍需在有驱动的机器上验收。细节见
  `docs/FINITE_STRAIN_COMPILED_BACKENDS.md`。
- 塑性 F-bar 尚未实现；编译后端状态见上文 V4 条目。

### 算例与维护

- thick-cylinder 线性硬化算例已简化配置和数据结构，并补充网格及塑性场绘图。
- 新增有限应变塑性最小 benchmark，覆盖单轴、剪切、非比例加载和 checkpoint 续算。
- 旧架构快照、已完成交接记录和已执行实施指南已从 `docs` 删除；当前保留架构、
  功能、迁移、数值算例规范及仍有效的技术开发文档。

## 当前验证记录

在项目虚拟环境中完成以下回归：

- 线性求解器、小变形 J2 材料和预处理：68 项通过；
- J2 结构、非线性约束、UL 和积分方案：89 项通过；
- 有限应变相关目标回归（材料、后端、装配、求解、checkpoint 和稳定化）：33 项
  通过；
- 相关源码通过 `compileall`，工作区差异通过 `git diff --check`。

全量测试目前在 `test_cook_membrane_updated_lagrangian` 的初始化阶段停止：
`approximation.evaluation_points` 与 quadrature 积分点坐标或顺序不一致。该问题不在
上述已通过的目标回归范围内，合并前仍需修复并重新运行完整测试。

## 待处理事项

1. 修复 UL Cook membrane 的积分点/近似点评估顺序不一致，并恢复全量回归通过。
2. 将 sin-cos、Chen Poisson 等线性 benchmark 逐步迁移到 `LinearAnalysis`，或明确
   撤回“统一线性分析入口”的架构承诺。
3. 在更大二维/三维工程网格上补充跨网格塑性区和性能数据；当前 V3b-NS 核心
   方案已完成，但工程级收敛曲线仍属于后续验证。
4. 在 CUDA 环境完成 Taichi GPU 验收，并对 Taichi 全局稀疏 scatter 做性能评估；
   不得直接复用无历史 Neo-Hookean 内核。
5. 计算生成的 VTU、逐点塑性应变和临时结果应保留在本地结果目录，不随源码提交。
