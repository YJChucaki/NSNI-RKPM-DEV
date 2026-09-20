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
- `NSRKPM`、`NSRKPMDEV` 已有实验性 Taylor 稳定化装配、差分切线测试和最小
  benchmark 接口。完整历史梯度模型、零能模态、网格细化与塑性区演化验收尚未
  完成，因此当前不能宣称达到正式 V3b-NS 能力。
- 塑性 F-bar 和 Numba/Taichi 编译后端尚未实现。

### 算例与维护

- thick-cylinder 线性硬化算例已简化配置和数据结构，并补充网格及塑性场绘图。
- 新增有限应变塑性最小 benchmark，覆盖单轴、剪切、非比例加载和 checkpoint 续算。
- 旧架构快照、已完成交接记录和已执行实施指南已从 `docs` 删除；当前保留架构、
  功能、迁移、数值算例规范及仍有效的技术开发文档。

## 当前验证记录

在项目虚拟环境中完成以下回归：

- 线性求解器、小变形 J2 材料和预处理：68 项通过；
- J2 结构、非线性约束、UL 和积分方案：89 项通过；
- 有限应变材料、装配、求解、checkpoint、稳定化原型、边界载荷、形函数存储和
  架构边界：50 项通过；
- 相关源码通过 `compileall`，工作区差异通过 `git diff --check`。

全量测试目前在 `test_cook_membrane_updated_lagrangian` 的初始化阶段停止：
`approximation.evaluation_points` 与 quadrature 积分点坐标或顺序不一致。该问题不在
上述已通过的目标回归范围内，合并前仍需修复并重新运行完整测试。

## 待处理事项

1. 修复 UL Cook membrane 的积分点/近似点评估顺序不一致，并恢复全量回归通过。
2. 将 sin-cos、Chen Poisson 等线性 benchmark 逐步迁移到 `LinearAnalysis`，或明确
   撤回“统一线性分析入口”的架构承诺。
3. 完成有限应变 NSRKPM/NSRKPMDEV 的历史场规则、零能模态、稳定化参数和网格
   细化验收后，再将实验入口升级为 V3b-NS。
4. 分别设计和验证塑性 F-bar 与编译后端；不得直接复用无历史 Neo-Hookean 内核。
5. 计算生成的 VTU、逐点塑性应变和临时结果应保留在本地结果目录，不随源码提交。
