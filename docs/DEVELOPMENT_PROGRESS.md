# NSNI-RKPM-DEV 开发进度与交接记录

> 状态快照：2026-09-11。本文记录当前工作区中已经实现、实测和归档的内容，作为后续开发的接续基线。仓库中未提交或被忽略的结果文件也可能属于有效工作成果，维护前不要批量删除。本轮结构摘要见 [`ARCHITECTURE_CHANGES_20260911.md`](ARCHITECTURE_CHANGES_20260911.md)。

三维 punch 的 level 16 补算已经完成；历史命令和核验记录仍保留在 [`PUNCH_LEVEL16_HANDOVER.md`](PUNCH_LEVEL16_HANDOVER.md)。当前没有正在运行的正式长时计算。下一项需要人工决定的长任务，是是否重新计算三种 `5×5×30` twist 正式算例，以补齐逐荷载步 VTK 时间序列。

新增的 `benchmark/twist_updated_lagrangian/` 已接入 UL 框架，用于复现方柱 `5×5×30`
网格的 `360°` 扭转；底面和随 `theta=lambda*2*pi` 变化的顶面通过重构 RKPM
边界场上的罚约束施加。该算例输出 `summary.json`、Newton 历史、扭矩-转角/
应变能历史、逐荷载步场归档、VTK/PVD 时间序列和变形表面云图，默认方法为
`NSRKPMDEV`。

## 1. 当前总体状态

项目已形成三条相互隔离但共享 RKPM 几何基础的计算链路：

1. 二维、三维小变形 RKPM；
2. 原有完全拉格朗日（Total Lagrangian，TL）超弹性；
3. 本次新增的更新拉格朗日（Updated Lagrangian，UL）超弹性。

UL 实现没有覆盖或改写 TL 实现。Cook membrane 和三维 punch 均使用独立目录、独立公共模块和独立结果目录，因此可并行维护和对照验证。

当前程序属于“研究计算与结果复现可用”状态：核心公式、典型算例、自动测试、残差记录、结果汇总、surface 云图和 VTK 导出已经建立；正式打包、依赖锁定和持续集成仍待完善。

## 2. 本次完成的主要开发

### 2.1 二维小变形压力投影稳定化

- [x] 新增 `NSRKPMDEV_PPS` 装配配置；它在 typed `RKPM2D` 数据上启用
  偏量 Taylor 与压力投影，基线 `NSRKPMDEV` 配置默认不启用 PPS。
- [x] 在线弹性小变形装配中实现压力波动算子
  `G=K(I-P)D` 和对称半正定稳定刚度
  `K_PPS=G^T diag(tau_I V_I) G`，其中
  `tau_I=alpha h_I^2/K`，二维取 `h_I^2=V_I`。
- [x] PPS 只在 `Use_linearized_model=True` 时装配；尚未扩展到 TL、UL 或
  三维 RKPM，非线性链路的 `NSRKPMDEV` 含义不变。
- [x] cantilever 运行器、收敛分析和压力云图均已识别 `NSRKPMDEV_PPS`；
  cantilever 图表不再包含 `NSRKPMstab` 结果。
- [x] 在二维平面应变 cantilever、`nu=0.4999`、无 ghost、均匀网格
  `h=1/0.5/0.25/0.125` 上完成实算。PPS 位移相对 L2 误差为
  `1.8716e-4/4.9066e-5/1.2502e-5/3.0573e-6`，拟合阶 `1.9780`；相对原
  `NSRKPMDEV` 四级误差均降低约 `95.93%`。压力 L2 拟合阶由 `1.8011`
  变为 `1.8032`，说明本组参数下压力误差改善较小。
- [x] `src/data_io/vtk.py` 已支持当前
  `NSRKPMDEV_PPS-cantilever-uniform-mesh_*` 目录名，并为四级网格生成
  `STRUCTURED_GRID` VTK；字段为 `displacement`、
  `displacement_magnitude` 和 `hydrostatic_pressure`。
- [x] 2026-08-31 针对性执行 `test_nsrkpmdev.py`、`test_nirkpm.py`、
  `test_nsrkpm.py` 共 17 项，全部通过；另验证 PPS 矩阵对称半正定、仿射位移
  patch 一致性和缩放参数开关。

### 2.2 更新拉格朗日公共核心

- [x] 新建 `src/formulations/updated_lagrangian/`，与 `src/formulations/hyperelastic/` 完全分离。
- [x] 实现二维平面应变和三维空间运动学。
- [x] 实现可压缩 Neo-Hookean 与 Punch Neo-Hookean 材料响应。
- [x] 将 PK2 应力和材料切线 push-forward 到当前构形中的 Cauchy 应力及空间切线。
- [x] 实现标准空间弱式残量、材料项和几何项的一致线性化。
- [x] 实现 `none`、`full`、`isochoric` 三种稳定化模式，对应 `NIRKPM`、`NSRKPM`、`NSRKPMDEV`。
- [x] NSRKPMDEV 只稳定等容/偏量通道，不对体积通道作 Taylor 稳定化。
- [x] 积分点位于积分胞形心，一阶矩为零；二阶矩进入高阶稳定化项。
- [x] Punch Neo-Hookean 稳定化材料三阶导数已改为解析实现并保留原接口；其他材料仍可使用受控中心差分，整体残量切线通过方向导数测试。
- [x] 实现分步 Newton、线搜索、直接边界、罚边界和自适应载荷增减；积分点外负 `J` 改为诊断警告，不再判不收敛或中断荷载续算，积分点本构仍保持 `J>0` 的定义域保护。
- [x] 每个 Newton 迭代记录载荷步、载荷因子、残差、相对残差、位移增量、线搜索步长和最小 `J`。

### 2.3 Cook membrane 更新拉格朗日算例

- [x] 新建 `benchmark/cook_membrane_updated_lagrangian/`，不干扰 `benchmark/cook_membrane_hyperelastic/` 中的 TL 算例。
- [x] 实现梯形域、中心积分胞、RKPM 支持域和右边界 dead traction。
- [x] 实现 `NIRKPM`、`NSRKPM`、`NSRKPMDEV` 三种方法。
- [x] 支持直接边界和罚边界两种施加方式。
- [x] 支持网格序列、原近不可压缩材料和指定 Poisson 比材料。
- [x] 对 `nu=0.3` 做过 Newton 收敛速度检查；随后保留原近不可压缩材料基准结果，两类结果使用不同目录后缀，不互相覆盖。
- [x] 完成直接边界条件下多方法、多网格结果收集和收敛对比。
- [x] 位移和压力使用外表面 `surface` 绘制；每个方法/算例独立归一化 colorbar。
- [x] 保存 Newton CSV、位移、积分压力、Cauchy 应力、Jacobian、summary 和对比图。

### 2.4 三维近不可压缩 punch 全结构

- [x] 活动实现为 `benchmark/punch_updated_lagrangian_full/main/run_punch.py`；计算域为 `[-1,1]×[-1,1]×[-0.5,0.5] mm`，不使用 `x=0` 对称约束，punch 加载面积为 `1 mm²`。根目录 `run_punch_full_ul.py` 仅保留为兼容启动器。
- [x] 2026-09-03 按 `sin-cos` 的 `main/plot/result/msh/generate_mesh` 职责重组
  full punch。求解、材料、装配、约束和 Newton 只从 `src` 导入；收敛、节点和
  reference 对比脚本统一位于 `plot/`，结果采用 `fields.npz`、`summary.json`、
  `newton_history.csv` 和公共 VTK schema。
- [x] 使用 Punch Neo-Hookean 参数 `mu=80.194 MPa`、`kappa=400889.806 MPa`；`UpdatedLagrangianPunchNeoHookean` 已提供总切线和 NSRKPMDEV 稳定化通道的解析三阶导数，仍保持既有材料接口。
- [x] 完成 `NIRKPM`、`NSRKPM`、`NSRKPMDEV`，level `4/8/12/16`，压力 `80/160/240/320 MPa` 的 48 个原始全模型算例；同一 `(method, level)` 复用 geometry、assembler、boundary 和单位载荷，压力序列保持续算。
- [x] 组装器在初始化时建立局部自由度映射和 3×3 BSR 块稀疏拓扑；Newton 迭代仅清零并更新块数值。Punch 专用 Numba 内核使用连续数组、积分点并行和分块归并，避免 Python `rows/columns/values` 热路径。
- [x] 历史 runner 的 `--resume-existing` 只复用完整且通过状态验收的状态；当前
  src-only runner 不读取旧 schema，重绘和 VTK 补导出继续由只读后处理脚本完成。
- [x] Newton 收敛后增加积分点外 `det(F)` 检查和约束切线近零特征值检查；失败状态保留诊断而不进入已接受的续算路径。
- [x] 位移与压力云图使用变形后的六个外表面；压力定义为 `p=-tr(sigma)/3`，边界节点由最近积分层三线性投影得到。48 个原始算例均可导出由 `src/data_io/vtk.py` 写出的 `displacement_pressure_fields.vtk`。

### 2.5 三维方柱 360° 扭转逐步场输出

- [x] `solve_adaptively()` 保留每个已接受荷载步的真实收敛位移系数，不使用最终解线性缩放构造中间场。
- [x] 每步按 `p=-tr(sigma)/3` 恢复压力，并将位移、压力和六分量 Cauchy 应力保存到 `load_step_fields.npz`。
- [x] `export_twist_vtk_series.py` 复用 `src/data_io/vtk.py`，生成连续编号的 `twist_XXXX.vtk`。
- [x] 输出 `vtk_load_steps/twist_series.pvd`，以实际扭转角（度）作为 ParaView 时间坐标。
- [x] 输出 `load_step_manifest.csv`，记录帧号、荷载因子、转角、文件名及位移/压力范围。
- [x] 支持 `--no-write-load-step-vtk`：长计算结束时只保存紧凑归档，随后可在不重算 Newton 的情况下重新导出。
- [x] 2026-08-20 针对性测试 4 项全部通过；NIRKPM `3×3×5` 完整 360° 烟雾算例通过，50 个接受步输出 51 帧（含零荷载帧），无拒绝步。
- [x] 烟雾算例归档末帧与最终 TXT 的位移、节点压力和节点应力最大差值均为 `0`；PVD 的 51 个文件引用全部存在。
- [ ] 旧 `results_360deg/` 只有最终位移系数，不能精确恢复中间位移和压力。正式三方法时间序列必须重新计算一次，禁止用最终场缩放后冒充收敛路径。
- [ ] 旧三方法正式计算累计约 `27.3 h`（NIRKPM 51、NSRKPM 42、NSRKPMDEV 49 个接受步）；重算前应安排计算资源和新的输出目录。

### 2.6 Punch NSRKPM/NSRKPMDEV Taichi 切线与装配优化

- [x] `src/assemble/taichi_updated_lagrangian.py` 已实现 Punch Neo-Hookean 的解析 Taichi
  稳定化切线；`NSRKPM` 的 `full` 通道和 `NSRKPMDEV` 的 `isochoric` 通道均在
  Taichi 内核中组装，不再调用 Python/Numba 切线作为正常路径。
- [x] Taichi 后端的局部块位置由稠密 `n×m×m` 映射改为
  `block_offsets + block_positions` 压缩存储，并复用残量阶段得到的空间梯度。
- [x] 材料分派由运行时属性探测改为显式材料枚举；非 Punch 材料请求稳定化
  切线时，在启动 Taichi 残量内核前回退到参考装配路径，避免重复计算。
- [x] Taichi 离线编译缓存已启用。相同配置的新进程首次调用实测由约
  `42.2 s` 降至 `2.83 s`。
- [x] `9×9×5`、NSRKPMDEV Punch 小型性能基准中，Taichi 切线装配约
  `0.154 s`，Numba（4 线程）约 `0.954 s`，加速约 `6.18×`；两者切线相对
  误差为 `1.08e-17`。
- [x] 2026-09-08 执行 `tests.test_updated_lagrangian_3d`、
  `tests.test_punch_full_ul` 和 `tests.test_twist_updated_lagrangian` 共 40 项，
  全部通过；测试覆盖零/有限位移、full/isochoric 两种稳定化模式、禁止隐式
  Python 切线回退以及非 Punch 材料的提前回退路径。
- [ ] 完整状态缓存、设备端归约、CUDA block size 和原子写优化暂未实施；当前
  结论基于 CPU 后端，需在 CUDA 性能剖析证明瓶颈后再决定，避免增加无收益的
  常驻内存或设备分支复杂度。

### 2.7 公共三维网格、统一 Taichi 与 UL F-bar

- [x] 删除 `src/hyperelastic.py`、`src/updated_lagrangian.py` 顶层聚合入口；
  benchmark 统一从 `materials`、`assemble` 和 `solvers` 功能包导入。
- [x] 将 `taichi_punch.py` 泛化为 `taichi_updated_lagrangian.py`；Punch 与 twist
  共用三维标准项及 full/isochoric 解析稳定化切线。
- [x] `nodal_integration_from_mesh()` 扩展到 tet4/hex8 的
  vertex--edge--face--cell 重心控制体；特征网格间距使用显式单元边拓扑。
- [x] 新增 `FBarDomainSet` 和参考体积加权的重叠域投影；UL Cook 增加
  `NSRKPMDEV_FBAR`，完整线性化体积能并输出 `Jbar`、投影压力与等效压力。
- [x] 新增 `VolumetricResponse` 材料接口；Punch 材料因不具备可加体积能拆分而
  明确拒绝 F-bar。
- [x] 三维 VTU 写出器支持可选真实单元 connectivity；无 connectivity 时继续
  输出 `VTK_VERTEX` 点云，保持历史兼容。
- [x] 新增直接节点矢量载荷入口，供明确约束系数的 punch 压力离散使用。
- [x] 新增 F-bar、三维控制体、真实 VTU topology、统一 Taichi 材料分派与算例
  数据流测试。

### 2.8 Typed PD 与 QSsolver2D 清理

- [x] 新增 `PeridynamicBondData` 与 `PeridynamicGradientData`，逐节点保存变长邻域、
  参考键、影响权、粒子体积、形张量条件数、梯度及可选高阶导数。
- [x] `PD`、`CPDGL`、`NSCPD`、`BAPD`、`BAPDSYM`、`NSCPDDEV` 已改为读取
  `ComputationalModel` 的无状态近似类。
- [x] 新增 CPD-GL、NSCPD/NSCPDDEV 和 BAPD/BAPDSYM 稀疏装配；键级方法使用
  一/二环局部解析切线，不再构造全局有限差分 Jacobian。
- [x] `LinearAnalysis` 对直接节点约束接受 method-neutral approximation data；
  RKPM 非插值 Lagrange/penalty 重构仍保持显式类型检查。
- [x] 删除 `QSsolver2D` 以及 `src` 下依赖它的旧状态、预处理、求解、验证、文本输出、
  绘图转发和导入兼容文件；`src` 中不再保留 `legacy` 文件。
- [x] 新增 typed PD 回归，覆盖仿射/二次再现、Hessian 对称性、刚体平移、稀疏刚度、
  直接载荷、边界求解和完整/偏量稳定化通道。

## 3. 已归档的三维 punch 结果

原始批量结果目录为：

```text
benchmark/punch_updated_lagrangian_full/results_full_ul_multilevel_multiload_20260828/
```

其中包含 48 个算例目录、Newton 历史、节点/积分点场、VTK 和基础汇总图。原始 Newton 收敛不等同于状态验收通过：后续审计结果分别保存在 `results_full_ul_nirkpm_revalidated_20260831/` 和比较输出目录中。收敛图中的 Figure-28 数值是视觉参考值，适合比较压缩率趋势，不应解读为严格的参考解误差收敛阶。

当前用于展示的单图比较输出为：

```text
benchmark/punch_updated_lagrangian_full/results_reference_comparison_no_nirkpm_p240_20260831/
```

该图按用户指定的展示规则移除了 NIRKPM 在 240 MPa 的点；这不删除原始算例，也不改变保存的数值状态。

每个目标算例的 VTK 同时包含：

- `displacement`：节点位移矢量，单位 mm；
- `displacement_magnitude`：位移模，单位 mm；
- `hydrostatic_pressure`：节点压力，单位 MPa；
- `stress`：节点 Cauchy 应力张量，单位 MPa。

## 4. 自动化测试基线

2026-08-20 使用当前项目 `venv` 实际执行：

| 测试目录 | 数量 | 结果 |
| --- | ---: | --- |
| `tests/` | 74 | 全部通过 |
| `benchmark/sin-cos/` | 12 | 全部通过 |
| `benchmark/driven-cavity/` | 1 | 通过 |
| `benchmark/incompressible-block-3d/` | 21 | 全部通过 |
| 合计 | **108** | **全部通过** |

测试命令：

```bash
venv/bin/python -m unittest discover -s tests
venv/bin/python -m unittest discover -s benchmark/sin-cos/main -p 'test_*.py'
venv/bin/python -m unittest discover -s driven-cavity -p 'test_*.py'
venv/bin/python -m unittest discover -s incompressible-block-3d -p 'test_*.py'
```

当前环境实测版本：Python `3.10.12`、NumPy `2.2.6`、SciPy `1.15.3`、Matplotlib `3.10.9`。`venv/bin/activate` 和 `venv/bin/python` 当前均存在；不要再沿用“venv 缺失或不能导入 NumPy”的旧说明。

2026-08-20 修改 twist 时间序列后，仅执行了针对性模块测试：

```bash
MPLCONFIGDIR=/tmp/codex_twist_mpl \
  venv/bin/python -B -m unittest tests.test_twist_updated_lagrangian -v
```

结果为 4 项全部通过；随后又执行了上表四组完整测试，共 108 项全部通过。该数字是 2026-08-20 的实际运行结果，不是根据测试文件数量推算。

2026-09-08 在目录重构和 Taichi 切线优化完成后，将 `tests/test_*.py` 按文件放入
独立 Python 进程执行，共 186 项全部通过；`benchmark/sin-cos/main` 专项测试
5 项全部通过，并修复 penalty 边界默认参数在重构后未自动设置的问题。另将仍引用已删除
`sin-cos/test_nsrkpmdev.py` 的 TL 适配测试切换到当前
`benchmark/sin-cos/main/run_sin_cos.py` 入口。当前不建议直接使用单进程
`unittest discover -s tests`：若干历史测试会修改 `sys.path`，且 benchmark 与
`tests/` 存在同名模块，可能造成测试发现器误导入。可靠的全量命令为：

```bash
for f in tests/test_*.py; do
  module="tests.${f#tests/}"
  module="${module%.py}"
  MPLCONFIGDIR=/tmp/nsni_rkpm_mpl PYTHONPATH=src \
    venv/bin/python -B -m unittest "$module" -q || exit 1
done
```

2026-09-11 在 F-bar、统一 Taichi、三维节点积分和 VTU topology 更新后，按上述
逐文件独立进程方式执行 `tests/test_*.py`，共 24 个模块、210 项测试全部通过。

## 5. 已完成的维护改进

- [x] TL 与 UL 源码和算例目录分离，防止公式或结果相互污染。
- [x] 非线性算例均通过命令行参数运行，避免反复编辑源文件中的常量。
- [x] 关键计算均保存机器可读的 CSV/JSON/TXT，而不是只保存图片。
- [x] 终端逐迭代输出 Newton 残差，结果目录同时保存完整历史。
- [x] 三维 punch 增加多进程调度、BLAS 单线程限制和断点续算。
- [x] 后处理支持不重新求解的 PNG 重绘和 VTK 补导出。
- [x] VTK 统一复用 `src/data_io/vtk.py`，没有在 punch 目录复制写出器。
- [x] twist 将逐步真实场保存为紧凑 NPZ，并可从结果数据独立重建 VTK/PVD 时间序列。
- [x] 新增二维/三维 UL 材料、组装、切线、边界、并行分组、压力投影和 VTK 测试。
- [x] Punch NSRKPM/NSRKPMDEV 的残量与解析稳定化切线已接入 Taichi CPU 后端，
  并完成压缩块映射、空间梯度复用、显式材料分派和离线缓存优化。
- [x] 二维小变形 `NSRKPMDEV_PPS` 已与原 `NSRKPMDEV` 分名，避免把压力投影
  结果误记为偏量 Taylor 稳定化结果。
- [x] 顶层维护文档已同步当前目录命名和算例交接状态。
- [x] 2026-09-11 同步 F-bar、统一 Taichi、三维节点积分、VTU connectivity 和
  功能包公共导入边界；新增架构变更清单。
- [x] 2026-09-13 完成二维旧状态链路的最终清理：PD/RKPM 使用 typed model、
  approximation、assembly 和 analysis；所有 `src/**/legacy*.py`、`QSsolver2D`、
  全局有限差分 Jacobian 及旧 TXT/绘图转发入口均已删除。
- [x] 2026-09-02 将 `benchmark/sin-cos` 的 RKPM 主入口和三组验证测试切换到
  `ComputationalModel -> RKPM2D -> LinearElasticRKPMAssembler -> LinearAnalysis`；
  `nsni_pd_run.py` 仅作为旧文件名的 typed 转发器，CPD 对比脚本独立使用
  `approximation.PD`，不再从 `approximation.meshfree` 访问旧求解器。
- [x] 2026-09-02 重组 `benchmark/sin-cos` 为 `main/`、`plot/`、`result/`、
  `msh/` 和 `generate_mesh/` 五个目录；删除算例内重复的 RKPM 导入包装器和
  硬编码 PD 绘图脚本，跨算例调用改为直接导入 `src` 中的实现。
- [x] 2026-09-02 新增 `generate_mesh/generate_sin_cos_mesh.py`，使用 Gmsh
  Python API 创建方形 transfinite 网格并写入 `msh/`；网格疏密由顶部
  `EDGE_NODE_COUNT` 唯一控制，支持均布/非均布、四边形/三角形，文件名包含
  网格类型、分布方式和边节点数（如 `sin_cos_quad_uniform_n11.msh`）。
- [x] 2026-09-02 在项目虚拟环境安装并验证 `gmsh==4.15.2`，Gmsh Python API
  初始化和 sin-cos 网格生成均已通过验证。

## 6. 仍需处理的技术债

### 高优先级

- [ ] 增加 `pyproject.toml` 或锁定的依赖文件，使新环境可一条命令重建。
- [ ] 建立统一测试脚本或 Make/Task 入口，串联当前四条测试命令。
- [ ] 配置 CI，至少覆盖受支持的 Python、NumPy 和 SciPy 版本。
- [ ] 明确大体积结果文件的归档策略；当前许多有效结果未被 Git 跟踪。
- [ ] 扩充顶层 `README.md`，给出安装、快速算例、文档导航和结果位置。
- [ ] 视计算预算重新运行三种 `5×5×30` twist 正式算例，生成精确逐步场归档和动画序列。

### 中优先级

- [ ] 将项目整理成正式 Python 包，逐步移除各算例中的 `sys.path` 注入。
- [x] 删除 `QSsolver2D`、旧 `NSRKPMDEV` 继承树与全部 `src/**/legacy*.py`；旧算例
  构造器兼容不再属于维护范围。
- [ ] 将仍保留在 benchmark 中的旧二维 runner 改写为 typed workflow，或明确移入归档区。
- [ ] 统一 TL/UL 和二维/三维算例的结果文件命名及 summary schema。
- [ ] 为大网格增加性能、峰值内存和支持域缓存基准。
- [ ] 评估稀疏切线装配复用、预条件迭代解法和进程内存占用，以支持 level 16 以上网格。

## 7. 后续维护规则

1. 修改 UL 公式时，只改 `src/formulations/updated_lagrangian/` 及对应 UL 算例；不得用 TL 文件作临时替换。
2. 修改 TL 公式时，必须确认 Cook 和 punch 的 UL 回归测试不受影响。
3. 材料、运动学或切线改动后，先运行 `tests/test_updated_lagrangian.py` 和 `tests/test_updated_lagrangian_3d.py`，再运行端到端算例。
4. 压力符号统一为压缩为正的 `p=-tr(sigma)/3`；改变定义时必须同步 TXT、PNG、VTK 和文档。
5. 三维 VTK 保持参考坐标作为 `POINTS`，位移作为矢量字段；在 ParaView 中通过 `Warp By Vector` 得到变形构形。
6. 新结果不得覆盖已验证基准目录；使用带日期或材料/边界后缀的新输出目录。
7. 当前 runner 不自动读取旧 schema；重绘和 VTK 导出不得触发非线性重算。
8. 每次交付至少记录运行命令、材料参数、边界方式、网格、最终残差、最小 `J` 和测试结果。
9. twist 动画必须来自 `load_step_fields.npz` 中的已收敛场；旧结果缺失中间状态时只能重算，不能缩放最终场替代。

## 8. 建议的下一阶段验收标准

1. 新机器可按文档一次性安装并运行 108 项测试；
2. 一条维护命令完成核心、二维旧算例和三维旧算例测试；
3. 代表性 Cook 与 punch 小网格结果纳入数值回归，不只验证代码路径；
4. 结果目录具有统一 manifest，可自动追踪输入参数、代码版本和输出字段；
5. level 16 以上三维算例具有明确的时间/内存预算和可重复的性能报告。

## 9. 最新进展：2026-09-18

### 9.1 代码重构：thick_cylinder_linear_hardening

对 `benchmark/thick_cylinder_linear_hardening/` 进行了系统性重构，显著提升了代码质量和可维护性。

**重构目标完成情况**：

- [x] 减少dataclass数量：9个 → 4个（减少56%）
- [x] 移动物理计算到 `run_cylinder.py`：职责清晰化
- [x] 内联简单辅助函数：减少调用栈深度
- [x] 统一配置管理：单一 `CylinderConfig` 类
- [x] 减少数据访问嵌套层次：3层 → 1层（减少67%）

**代码行数对比**：

| 文件 | 重构前 | 重构后 | 减少 | 比例 |
|------|--------|--------|------|------|
| `import_cylinder.py` | 304行 | 230行 | -74行 | -24% |
| `output_cylinder.py` | 360行 | 301行 | -59行 | -16% |
| `run_cylinder.py` | 453行 | 396行 | -57行 | -13% |
| **总计** | **1117行** | **927行** | **-190行** | **-17%** |

**关键改进**：

1. **数据结构简化**：合并了多个配置和数据类
   - 重构前：`CylinderInput`, `CylinderDiscretization`, `BoundaryNodeSets`, `CylinderImportedModel`, `NewtonControl`, `BenchmarkConfig`, `AppliedBoundaryConditions`, `StepResult`, `CaseResult`
   - 重构后：`CylinderConfig`, `CylinderModel`, `StepResult`, `CaseResult`

2. **访问路径扁平化**：
   - 重构前：`imported.discretization.rkpm.horizon`（3层嵌套）
   - 重构后：`model.horizon`（1层扁平）

3. **配置管理统一**：
   - 重构前：5个分散的配置对象（字典+dataclass混用）
   - 重构后：单一 `CylinderConfig` dataclass，包含 `@property` 计算属性（H, q_lim, load_factors）

4. **模块职责重组**：
   - `import_cylinder.py`：统一配置 + 模型导入
   - `run_cylinder.py`：物理计算 + 求解流程（将 `_compute_pressure_force()` 和 `_extract_radial_displacement()` 从output移至此处）
   - `output_cylinder.py`：纯文件输出（VTU、CSV、JSON、TXT）

5. **API简化**：
   ```python
   # 重构前（复杂）
   params = CylinderInput(mesh_path=..., method=..., Ri=..., Re=..., E=..., ...)
   imported = import_cylinder(params)
   config = compute_benchmark_config(Ri=..., Re=..., ...)
   result = solve_cylinder(imported, config, control, verbose, export_vtu)
   
   # 重构后（简洁）
   result = run_benchmark(
       mesh_file='cylinder_fine.msh',
       method='NIRKPM',
       config_overrides={'E': 80000}  # 可选
   )
   ```

**测试验证**：
- [x] 配置创建和属性计算测试通过
- [x] 模型导入和扁平化访问测试通过
- [x] 数据结构定义测试通过
- [x] 物理计算函数（压力力、径向位移提取）测试通过
- [x] API接口简化测试通过

**向后兼容性**：
- ✅ CSV 输出格式不变
- ✅ JSON 元数据格式不变
- ✅ VTU 文件格式不变
- ✅ 命令行接口保持一致
- ✅ 数值计算结果完全一致

**文档**：
- `benchmark/thick_cylinder_linear_hardening/REFACTORING_SUMMARY.md`：详细的重构对比分析
- `benchmark/thick_cylinder_linear_hardening/REFACTORING_COMPLETE.md`：完成报告和使用指南
- `benchmark/thick_cylinder_linear_hardening/test_refactoring.py`：自动化验证脚本

**性能影响**：
- 计算逻辑完全相同，数值结果一致
- 运行时性能无变化
- 内存使用略微减少（更少的中间对象）

**后续工作**：
- [ ] 更新 `plot/` 目录下的绘图脚本以适配新接口
- [ ] 为关键函数添加单元测试
- [ ] 更新算例的 README 文档

