# NSNI-RKPM-DEV 程序功能与运行维护指南

> 更新日期：2026-08-31。本文面向程序使用者和后续维护者，列出当前可用功能、推荐命令、结果字段、ParaView 操作、测试方法和常见故障处理。

## 1. 项目功能概览

NSNI-RKPM-DEV 用于实现和比较下列再生核粒子法（RKPM）离散：

| 方法 | 直接节点积分 | Taylor/NSNI | 压力投影 | 稳定化通道 |
| --- | --- | --- | --- | --- |
| `NIRKPM` | 是 | 无 | 无 | 无 |
| `NSRKPM` | 是 | 有 | 无 | 完整体积 + 偏量 |
| `NSRKPMDEV` | 是 | 有 | 无 | 仅偏量/等容 |
| `NSRKPMDEV_PPS` | 是 | 有 | 有 | 偏量 Taylor + 压力波动 |

`NSRKPMDEV_PPS` 当前只用于二维线弹性小变形；有限变形和三维方法仍使用前三种
名称及原有公式，不应仅凭名称把 PPS 参数传入 TL/UL 求解器。

当前支持：

- 二维、三维小变形线弹性；
- 二维和三维有限变形超弹性；
- Total Lagrangian 与 Updated Lagrangian 两套独立公式；
- 普通与近不可压缩材料；
- 直接和罚边界条件；
- 分步 Newton、自适应载荷、线搜索、续算和残差记录；
- TXT、CSV、JSON、Markdown、PNG、PDF 和 VTK 输出；
- 三维算例的方法/网格进程级并行。

## 2. 运行环境

### 2.1 当前可用环境

从仓库根目录执行：

```bash
source venv/bin/activate
python --version
```

也可以不激活环境，始终使用明确解释器：

```bash
venv/bin/python path/to/script.py
```

2026-08-20 实测环境：

- Python `3.10.12`；
- NumPy `2.2.6`；
- SciPy `1.15.3`；
- Matplotlib `3.10.9`。

当前 `venv/bin/activate` 已存在。若出现旧终端中的 `No such file or directory`，先确认当前目录确实是 `/home/enine/Documents/Python/NSNI-RKPM-DEV`，然后执行：

```bash
ls venv/bin/activate venv/bin/python
source venv/bin/activate
```

若出现 `ModuleNotFoundError: matplotlib`，说明调用的不是当前已配置环境；优先改为 `venv/bin/python`，不要假设任意名为 `python` 的解释器都包含项目依赖。

## 3. 小变形算例

### 3.1 二维正弦制造解

```bash
venv/bin/python sin-cos/nsni_pd_run.py
venv/bin/python sin-cos/analyze_sin_cos_convergence.py
venv/bin/python sin-cos/plot_rkpm_contours.py
```

用于验证分片统一、线性/二次再现、梯度、Hessian、误差收敛和三种基线稳定化策略。

### 3.2 二维线弹性悬臂梁

```bash
venv/bin/python cantilever/nsni_pd_run_cantilever.py \
  --methods NSRKPMDEV_PPS --levels 0 1 2 3 \
  --nu 0.4999 --mesh-type uniform
venv/bin/python cantilever/analyze_cantilever_convergence.py \
  --nu 0.4999 --mesh-type uniform
venv/bin/python cantilever/plot_cantilever_contours.py \
  --level 3 --nu 0.4999 --mesh-type uniform
```

默认方法列表为 `NIRKPM`、`NSRKPM`、`NSRKPMDEV` 和
`NSRKPMDEV_PPS`；cantilever 汇总和图件不包含 `NSRKPMstab`。当前
`nu=0.4999` 均匀网格实测中，PPS 位移相对 L2 误差拟合阶为 `1.9780`，四级
误差相对原 `NSRKPMDEV` 均降低约 `95.93%`；压力 L2 拟合阶为 `1.8032`，
与原方法 `1.8011` 基本相同。

导出四级位移和压力 VTK：

```bash
venv/bin/python common/write_rkpm_vtk.py \
  --case cantilever --methods NSRKPMDEV_PPS \
  --mesh-type uniform --levels 0 1 2 3 \
  --basis-order linear --ghost-layer false --nu 0.4999 \
  --output-dir cantilever/vtk/NSRKPMDEV_PPS_nu0.4999
```

每个 VTK 是参考坐标下的 `STRUCTURED_GRID`，包含 `displacement`、
`displacement_magnitude` 和 `hydrostatic_pressure`。

### 3.3 驱动腔

```bash
venv/bin/python driven-cavity/nirkpm_driven_cavity.py
venv/bin/python driven-cavity/nsrkpm_driven_cavity.py
venv/bin/python driven-cavity/nsrkpmdev_driven_cavity.py
```

用于检查 RKPM 非插值边界约束和近不可压缩压力响应。

### 3.4 Patch Test

```bash
venv/bin/python patch-test/nsrkpmdev_patch_test.py --degree 1 --strict
```

`--strict` 会在再现、残量或求解误差超限时返回失败状态，适合维护后的快速数值验收。

### 3.5 三维不可压缩块

```bash
venv/bin/python incompressible-block-3d/validate_rkpm3d.py
venv/bin/python incompressible-block-3d/run_incompressible_block3d.py
venv/bin/python incompressible-block-3d/run_full_block3d.py
```

该目录还包含刚度秩、三维切片、收敛图和 VTK 后处理工具。

## 4. Total-Lagrangian 超弹性

原 TL 实现继续保留：

```text
common/hyperelastic/
cantilever_hyperelastic/
cook_membrane_hyperelastic/
punch_hyperelastic/
```

例如 TL Cook membrane：

```bash
venv/bin/python cook_membrane_hyperelastic/run_cook_membrane.py \
  --resolutions 4,8,16
```

维护 UL 程序时不要修改这些文件来“同步公式”；TL 和 UL 的弱式、应力度量和切线构造不同。

## 5. Updated-Lagrangian Cook membrane

### 5.1 默认小算例

```bash
venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py
```

默认运行 `4×4`、NSRKPMDEV、罚边界的 UL Cook 算例。

### 5.2 三种方法与直接边界

直接边界下分别运行三种方法：

```bash
venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NIRKPM \
  --boundary-enforcement direct

venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NSRKPM \
  --boundary-enforcement direct

venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NSRKPMDEV \
  --boundary-enforcement direct
```

程序在终端逐项打印每个载荷步和 Newton 迭代的残差。完成后生成三方法直接边界对比：

```bash
venv/bin/python \
  cook_membrane_updated_lagrangian/collect_direct_method_comparison.py
```

### 5.3 指定 Poisson 比

保持剪切模量不变，使用 `nu=0.3`：

```bash
venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12 --method NSRKPMDEV \
  --poisson-ratio 0.3 --boundary-enforcement direct
```

程序会由 `mu` 和 `nu` 换算体积模量，并在目录名中加入材料后缀，避免覆盖近不可压缩基准。

### 5.4 关键求解参数

| 参数 | 作用 |
| --- | --- |
| `--load-steps` | 名义载荷步数 |
| `--initial-load-increment` | 覆盖默认初始载荷增量 |
| `--load-increment-growth` | 成功后增量放大倍数 |
| `--maximum-load-increment` | 最大载荷增量 |
| `--minimum-load-increment` | 失败二分的停止下限 |
| `--max-iterations` | 单个载荷步最大 Newton 次数 |
| `--residual-tolerance` | 相对残差容限 |
| `--higher-tangent-step` | 稳定化材料高阶导数差分步长 |
| `--output-root` | 独立输出根目录 |

近不可压缩材料默认初始增量为 `min(1/load_steps, 0.05*mu/kappa)`，用于跨过零位移附近的强非线性区。不要为了加速而盲目增大该参数；应同时检查拒绝步、最终残差和最小 `J`。

## 6. Updated-Lagrangian 三维 punch

### 6.1 全结构与参数

- 模型：`[-1,1]×[-1,1]×[-0.5,0.5] mm` 全结构；
- 材料：Punch Neo-Hookean；
- 方法：`NIRKPM`、`NSRKPM`、`NSRKPMDEV`；
- 目标网格：full level `4、8、12、16`；
- 目标荷载：`80、160、240、320 MPa`；
- 默认结果：`punch_updated_lagrangian_full/results_full_ul/`；2026-08-28 的 48 个原始批量结果归档在 `results_full_ul_multilevel_multiload_20260828/`。

### 6.2 三方法多进程计算

推荐命令：

```bash
venv/bin/python \
  punch_updated_lagrangian_full/run_punch_full_ul.py \
  --methods NIRKPM,NSRKPM,NSRKPMDEV \
  --levels 4,8,12,16 --pressures 80,160,240,320 \
  --workers 3 --assembly-backend numba --assembly-threads 0 \
  --boundary-enforcement penalty \
  --resume-existing \
  --output-root \
  punch_updated_lagrangian_full/results_full_ul
```

并行原则：不同方法/网格组可由 `--workers` 并行，同组压力顺序续算。每个 `(method, level)` 只初始化一次 geometry、assembler、boundary 和单位载荷。`--assembly-backend numba` 在单个组内按积分点并行；`--assembly-threads 0` 会在多个进程之间分配可用核数。避免把 `--workers` 和 `--assembly-threads` 都设置为 CPU 总核数，否则会发生超额并行。

### 6.3 组装与材料性能路径

三维 punch 组装器在初始化时预建局部自由度映射和 3×3 BSR 稀疏矩阵拓扑；后续 Newton 迭代只更新连续 BSR 数值块。对 Punch Neo-Hookean，解析 `dD/dE` 已替换稳定化切线中的差分三阶导数，外部调用接口仍保留 `tangent_derivative(F, channel, relative_step)`。

Numba 后端将支持域、梯度、Hessian 打包为连续数组，并行计算积分点响应和局部切线；每个 chunk 先写线程私有缓冲，再归并到残量和 BSR 数值。`--assembly-chunk-size` 控制单个并行工作缓冲的积分点数，默认 `64`；通常先选择 Numba 后端和合理线程数，再考虑增大进程数。

### 6.4 断点续算

保留原输出目录并再次加入 `--resume-existing`。程序只会考虑同时具有 `summary.json` 和 `displacement_coefficients_mm.txt` 的完整算例；默认还会在复用前执行积分点外 `J` 与切线稳定性验收。未通过的旧状态不会作为下一荷载初值。不要手工创建空 summary 来绕过计算。

### 6.5 状态有效性与稳定性验收

Newton 残差收敛后，程序默认执行两项独立验收：

- `--offgrid-jacobian-check`：在节点中心控制体的全部棱点计算 `det(F)`，其中各坐标均取相邻节点中点的子集也覆盖节点间子单元中心；默认要求严格大于 `--minimum-offgrid-jacobian=1e-8`；
- `--tangent-stability-check`：对施加直接或罚边界约束后的切线，采用稀疏 shift-invert Lanczos 提取零点附近特征值；低于 `-1e-6` 的模态默认判为不稳定，可用 `--stability-eigenvalue-tolerance` 调整。

通过验收的 `summary.json` 包含 `state_validation_passed`、积分点外最小 `J`、对应坐标、采样数和零点附近切线特征值。失败状态只写诊断 JSON 与拒绝位移系数，不写新的已接受 summary。`--no-offgrid-jacobian-check`、`--no-tangent-stability-check` 仅用于受控诊断。

### 6.6 不重新求解的 surface 云图重绘

```bash
venv/bin/python \
  punch_updated_lagrangian_full/run_punch_full_ul.py \
  --replot-existing --levels 4,8,12,16 \
  --output-root \
  punch_updated_lagrangian_full/results_full_ul
```

位移和压力绘制在变形后的六个外表面；每个算例独立计算 colorbar 范围。该命令只读取现有结果，不进行 Newton 求解。

### 6.7 不重新求解的 VTK 导出

```bash
venv/bin/python \
  punch_updated_lagrangian_full/run_punch_full_ul.py \
  --export-vtk-existing --levels 4,8,12,16 \
  --output-root \
  punch_updated_lagrangian_full/results_full_ul
```

每个算例生成：

```text
displacement_pressure_fields.vtk
```

VTK 是 `STRUCTURED_GRID`，包含 `displacement`、`displacement_magnitude`、`hydrostatic_pressure` 和 `stress`。同时保存 `surface_cauchy_stress_mpa.txt`，六分量顺序为 `xx, yy, zz, xy, yz, zx`。

### 6.8 汇总与收敛图

```bash
venv/bin/python \
  punch_updated_lagrangian_full/summarize_punch_results.py \
  punch_updated_lagrangian_full/results_full_ul \
  --levels 4,8,12,16

venv/bin/python \
  punch_updated_lagrangian_full/plot_level_convergence.py
```

汇总脚本只读取所选 level 的 `summary.json`。对需要同时呈现状态验收和 Figure-28 视觉参考值的比较，使用 `plot_validated_reference_comparison.py`；该参考值用于趋势对照，不应作为严格误差收敛阶。当前展示版可通过 `--omit-from-comparison NIRKPM:240` 移除指定方法/荷载的点，而不会删除原始算例。

## 7. Updated-Lagrangian 方柱扭转

`twist_updated_lagrangian/run_twist_ul.py` 复现 `方柱扭转.tex` 的三维方柱
大扭转算例：参考域为 `[-0.5,0.5]×[-0.5,0.5]×[0,6] mm`，材料参数为
`mu=5704.7 MPa`、`K=283333 MPa`，底面固定，顶面绕 `z` 轴规定
`360°` 非齐次目标位移，侧面自由。边界采用罚函数约束，文档建议的 `5×5×30`
节点网格可这样运行：

```bash
venv/bin/python twist_updated_lagrangian/run_twist_ul.py \
  --method NSRKPMDEV --nodes 5x5x30 \
  --penalty-factor 100 --initial-load-increment 0.005 \
  --maximum-load-increment 0.02
```

可用方法为 `NIRKPM`、`NSRKPM` 和 `NSRKPMDEV`。罚约束中的非齐次顶面目标值按
`theta=lambda*2*pi` 逐步更新。输出目录中的
`summary.json`、`newton_history.csv`、`torque_twist_history.csv`、节点/积分点
场文件、`displacement_pressure_fields.vtk` 和两个外表面云图与三维 punch
算例保持同一组织方式；扭矩和应变能随转角记录在 `torque_twist_history.csv`。

### 7.1 逐荷载步 VTK/PVD 时间序列

新求解默认把零荷载状态和每个已接受荷载步的真实节点位移、压力及六分量
Cauchy 应力写入：

```text
load_step_fields.npz
vtk_load_steps/twist_0000.vtk
vtk_load_steps/twist_0001.vtk
...
vtk_load_steps/load_step_manifest.csv
vtk_load_steps/twist_series.pvd
```

每个 VTK 包含 `displacement`、`displacement_magnitude`、
`hydrostatic_pressure` 和 `stress`。PVD 的时间坐标为扭转角度，可直接用于动画。
如果长计算阶段只想保存紧凑归档，可加 `--no-write-load-step-vtk`；随后运行：

```bash
venv/bin/python twist_updated_lagrangian/export_twist_vtk_series.py \
  twist_updated_lagrangian/results_updated_lagrangian
```

参数既可给单个算例目录，也可给包含多个算例的结果根目录。该命令只读取
`nodes_mm.txt` 和 `load_step_fields.npz`，不执行 Newton。

### 7.2 旧正式结果的限制

`twist_updated_lagrangian/results_360deg/` 中现有三种方法只保存了最终位移系数；
`torque_twist_history.csv` 只有荷载因子、扭矩、能量和 `J` 范围，没有中间位移
自由度。因此无法从旧数据精确输出每个荷载步的位移和压力，必须重新计算一次。
禁止把最终位移按荷载因子缩放后作为非线性收敛路径。

旧正式结果分别记录 NIRKPM 51、NSRKPM 42、NSRKPMDEV 49 个接受步，累计计算
约 `27.3 h`。是否重算应在安排计算资源和新输出目录后再决定。

## 8. ParaView 查看 VTK

1. 打开某算例的 `.vtk`；三维 punch 通常名为
   `displacement_pressure_fields.vtk`，二维 cantilever 位于
   `cantilever/vtk/NSRKPMDEV_PPS_nu0.4999/`；
2. 点击 `Apply`；
3. Representation 选择 `Surface`；
4. 压力云图选择 `hydrostatic_pressure`；
5. 位移模云图选择 `displacement_magnitude`；
6. 查看变形构形时添加 `Warp By Vector`；
7. Vectors 选择 `displacement`，Scale Factor 取 `1`；
8. 在 Warp 后对象上再次按压力或位移模着色。

VTK 的 `POINTS` 是参考坐标，不要在读入后再把坐标手工加一次位移，否则会造成双重变形。

twist 动画应直接打开 `vtk_load_steps/twist_series.pvd`，再执行上述 Surface、
Warp By Vector 和着色步骤。ParaView 会按 PVD 中的扭转角时间值播放所有帧。

## 9. 结果字段说明

### 9.1 Newton 历史

`newton_history.csv` 主要字段：

- `load_step`；
- `load_factor`；
- `iteration`；
- `residual_norm`；
- `relative_residual`；
- `increment_norm`；
- `step_length`；
- `minimum_jacobian`。

正常收敛不要求每次迭代严格单调，但接受步应在容限内结束；线搜索或载荷二分后恢复下降属于正常行为。若残差长期平台、反复达到最大迭代数或 `J` 接近零，应检查切线、载荷增量和边界条件，而不是只放宽容限。

### 9.2 三维 punch 压力

压力统一为：

```text
p = -tr(sigma) / 3
```

压缩为正。`integration_pressure_mpa.txt` 是积分点压力；`surface_pressure_mpa.txt` 是投影到节点后的 surface/VTK 压力。比较 PNG、TXT 和 VTK 范围时必须比较同一种场。

### 9.3 位移

- `displacement_coefficients_mm.txt`：RKPM 非插值未知系数；
- `displacement_mm.txt`：节点处重构物理位移；
- `integration_displacement_mm.txt`：积分点重构位移。

云图和 VTK 使用 `displacement_mm.txt`，不能直接把系数当作节点物理位移。

## 10. 测试与交付检查

完整测试：

```bash
venv/bin/python -m unittest discover -s tests
venv/bin/python -m unittest discover -s sin-cos -p 'test_*.py'
venv/bin/python -m unittest discover -s driven-cavity -p 'test_*.py'
venv/bin/python -m unittest discover -s incompressible-block-3d -p 'test_*.py'
```

2026-08-20 完整执行上述四组命令：`tests/` 74 项、`sin-cos/` 12 项、
`driven-cavity/` 1 项、`incompressible-block-3d/` 21 项，共 108 项全部通过。
2026-08-31 针对 PPS 改动执行：

```bash
python3 -m unittest \
  sin-cos/test_nsrkpmdev.py \
  sin-cos/test_nirkpm.py \
  sin-cos/test_nsrkpm.py
```

共 17 项全部通过。公共 VTK 导出器随后实际写出并校验了四个 cantilever
`NSRKPMDEV_PPS` 文件，点数分别为 `637/2425/9457/37345`。

只修改 UL 核心时，至少先运行：

```bash
venv/bin/python -m unittest \
  tests.test_updated_lagrangian \
  tests.test_updated_lagrangian_3d \
  tests.test_cook_membrane_updated_lagrangian \
  tests.test_punch_full_ul \
  tests.test_twist_updated_lagrangian
```

交付前还应确认：

- 最终相对残差满足设定容限；
- 所有积分点 `J>0`；
- 直接边界误差或罚边界误差在可接受范围；
- 载荷合力与几何面积一致；
- summary 中材料、网格、边界和荷载与目录名一致；
- PNG 使用 surface，且方法之间没有错误共享 colorbar；
- VTK 通过 common 校验并可在 ParaView 打开。
- PPS 改动必须确认原 `NSRKPMDEV` 的 `Pressure_projection_scale` 默认仍为 `0`。

## 11. 性能维护建议

- 三种方法并行优先使用 `--workers 3`；
- 保持每个进程的 BLAS 线程数为 1，避免 CPU 超额订阅；
- 同一方法的压力必须顺序续算，不能把四个压力完全拆散并行；
- 大网格先跑单一方法和最低压力，估算内存与单步时间；
- 使用 `--resume-existing`，避免因中断重复已完成算例；
- PNG 重绘和 VTK 导出使用专用选项，不要重跑 Newton；
- twist 只有存在 `load_step_fields.npz` 时才能免 Newton 重导逐步 VTK；旧 final-only 结果不满足条件；
- level 16 以上计算前检查可用内存，当前代码尚未实现单算例的分布式并行。

## 12. 常见问题

### 12.1 `venv/bin/activate` 不存在

确认仓库路径和 `venv/` 是否完整。当前工作区已具有该文件；若在其他副本中缺失，需要重新建立环境，不能只复制 `activate` 文件。

### 12.2 `ModuleNotFoundError: matplotlib`

使用了错误解释器。执行：

```bash
venv/bin/python -c "import numpy, scipy, matplotlib"
```

通过后再用同一个 `venv/bin/python` 运行算例。

### 12.3 三维计算很慢

RKPM 支持域、Hessian、高阶稳定化、稀疏切线和 Newton 多次重组装共同决定成本。多进程只能并行独立算例；level 加倍会显著增加节点、自由度、支持域和内存，不能按线性时间估计。

### 12.4 NSRKPMDEV 细网格点值不是单调收敛

局部 punch 荷载下的中心点位移对支持域和稳定化敏感。先检查残差、`J`、边界误差、加载面积和独立重算；这些均正常时，轻微非单调不等同于程序错误。

`NSRKPMDEV_PPS` 目前不能作为 TL、UL 或三维求解方法选择；若需要扩展，必须先
推导相应构形下的压力投影残量和一致切线，不能直接复用小变形常刚度矩阵。

### 12.5 VTK 中看不到变形

VTK 默认显示参考网格。添加 `Warp By Vector` 并选择 `displacement`；不要改为点显示，Representation 应使用 `Surface`。

### 12.6 twist 导出器提示没有 `load_step_fields.npz`

说明结果来自旧版求解器，只保存了最终场。标量扭矩历史不足以恢复中间位移和
压力；使用更新后的 `run_twist_ul.py` 重算一次。不要用最终 VTK 复制或缩放生成
看似完整但不满足逐步平衡的动画。

## 13. 文档维护约定

- 开发完成情况和测试数字更新到 `DEVELOPMENT_PROGRESS.md`；
- 模块依赖、公式边界和数据流更新到 `PROGRAM_ARCHITECTURE.md`；
- 用户命令、参数、结果字段和故障处理更新到本文件；
- 算例特有的数值结果保留在各结果目录报告中，不在三份顶层文档复制完整表格；
- 命令行参数变化时，同步修改算例 README 和本文件；
- 测试数量只记录实际执行结果，不根据测试文件数估算。
